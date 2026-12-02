/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "RecordBatchBuilder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <numeric>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>

#include "ActivityBuffers.h"
#include "ITraceActivity.h"
#include "TypedMetadataJson.h"

namespace libkineto {
namespace {

template <typename T>
constexpr RecordBatchColumnType columnType() {
  if constexpr (std::is_same_v<T, int64_t>) {
    return RecordBatchColumnType::Int64;
  } else if constexpr (std::is_same_v<T, uint64_t>) {
    return RecordBatchColumnType::UInt64;
  } else if constexpr (std::is_same_v<T, double>) {
    return RecordBatchColumnType::Float64;
  } else if constexpr (std::is_same_v<T, bool>) {
    return RecordBatchColumnType::Bool;
  } else {
    static_assert(std::is_same_v<T, std::string_view>);
    return RecordBatchColumnType::String;
  }
}

size_t columnWidth(RecordBatchColumnType type) {
  switch (type) {
    case RecordBatchColumnType::Int64:
    case RecordBatchColumnType::UInt64:
    case RecordBatchColumnType::Float64:
      return 8;
    case RecordBatchColumnType::Bool:
      return 1;
    case RecordBatchColumnType::String:
      return sizeof(uint32_t);
  }
  return 0;
}

template <typename T>
void store(RecordBatchColumn& column, size_t row, T value) {
  std::memcpy(column.data.data() + row * sizeof(T), &value, sizeof(T));
}

template <typename T>
void appendJsonScalar(std::string& json, T value) {
  auto out = std::back_inserter(json);
  if constexpr (std::is_same_v<T, std::string_view>) {
    fmt::format_to(out, "\"{}\"", value);
  } else if constexpr (std::is_same_v<T, double>) {
    if (std::isfinite(value)) {
      fmt::format_to(out, "{}", value);
    } else {
      fmt::format_to(out, "\"{}\"", value);
    }
  } else {
    fmt::format_to(out, "{}", value);
  }
}

// Columns of one batch or table, in first-set order. Rows are added in
// ascending order, and each column grows to a row when it is set there.
class ColumnSet {
 public:
  // The first value for a (row, name, type) wins, as in GenericTraceActivity's
  // metadata map.
  template <typename T>
  void set(size_t row, std::string_view name, T value) {
    auto& builder = this->builder(name, columnType<T>(), /*list=*/false);
    builder.fit(row + 1);
    auto& column = builder.column;
    if (column.valid[row]) {
      return;
    }
    column.valid[row] = 1;
    if constexpr (std::is_same_v<T, std::string_view>) {
      auto& codes = builder.codes;
      auto it = codes.find(value);
      if (it == codes.end()) {
        it = codes.emplace(value, static_cast<uint32_t>(codes.size())).first;
      }
      store(column, row, it->second);
    } else if constexpr (std::is_same_v<T, bool>) {
      store(column, row, static_cast<uint8_t>(value));
    } else {
      store(column, row, value);
    }
  }

  // Values are appended. Until finish(), offsets[row + 1] holds the row's
  // length.
  void setList(
      size_t row,
      std::string_view name,
      const std::vector<int64_t>& values) {
    auto& builder =
        this->builder(name, RecordBatchColumnType::Int64, /*list=*/true);
    builder.fit(row + 1);
    auto& column = builder.column;
    if (column.valid[row]) {
      return;
    }
    column.valid[row] = 1;
    const auto* bytes = reinterpret_cast<const uint8_t*>(values.data());
    column.data.insert(
        column.data.end(), bytes, bytes + values.size() * sizeof(int64_t));
    column.offsets[row + 1] = static_cast<int64_t>(values.size());
  }

  std::vector<RecordBatchColumn> finish(size_t rows) && {
    std::vector<RecordBatchColumn> columns;
    columns.reserve(builders_.size());
    for (auto& builder : builders_) {
      builder.fit(rows);
      auto& column = builder.column;
      auto& codes = builder.codes;
      column.dictionary.resize(codes.size());
      while (!codes.empty()) {
        auto node = codes.extract(codes.begin());
        column.dictionary[node.mapped()] = std::move(node.key());
      }
      std::partial_sum(
          column.offsets.begin(), column.offsets.end(), column.offsets.begin());
      if (std::ranges::all_of(column.valid, std::identity{})) {
        column.valid.clear();
      }
      columns.push_back(std::move(column));
    }
    return columns;
  }

 private:
  struct Builder {
    RecordBatchColumn column;
    std::map<std::string, uint32_t, std::less<>> codes;
    bool list{false};

    void fit(size_t rows) {
      if (column.valid.size() >= rows) {
        return;
      }
      column.valid.resize(rows);
      if (list) {
        column.offsets.resize(rows + 1);
      } else {
        column.data.resize(rows * columnWidth(column.type));
      }
    }
  };

  Builder& builder(
      std::string_view name,
      RecordBatchColumnType type,
      bool list) {
    auto it = index_.find(std::tuple{name, type, list});
    if (it == index_.end()) {
      it = index_.emplace(std::tuple{name, type, list}, builders_.size()).first;
      auto& builder = builders_.emplace_back();
      builder.column.name = name;
      builder.column.type = type;
      builder.list = list;
    }
    return builders_[it->second];
  }

  std::map<
      std::tuple<std::string, RecordBatchColumnType, bool>,
      size_t,
      std::less<>>
      index_;
  std::vector<Builder> builders_;
};

// Sends top-level scalars and integer lists to typed columns and writes
// everything else into one JSON object.
class BatchMetadataVisitor final : public ITypedMetadataVisitor {
 public:
  BatchMetadataVisitor(ColumnSet& columns, size_t row)
      : columns_(columns), row_(row) {}

  [[nodiscard]] bool visitedAny() const {
    return visitedAny_;
  }

  // The body of a JSON object, without the braces.
  [[nodiscard]] std::string json() && {
    return std::move(json_);
  }

 private:
  void visitValue(const MetadataField<int64_t>& field, int64_t value) override {
    scalar(field.name, value);
  }

  void visitValue(const MetadataField<uint64_t>& field, uint64_t value)
      override {
    scalar(field.name, value);
  }

  void visitValue(const MetadataField<double>& field, double value) override {
    scalar(field.name, value);
  }

  void visitValue(const MetadataField<bool>& field, bool value) override {
    scalar(field.name, value);
  }

  void visitValue(
      const MetadataField<std::string>& field,
      std::string_view value) override {
    scalar(field.name, value);
  }

  void visitValue(
      const MetadataField<std::vector<int64_t>>& field,
      const std::vector<int64_t>& value) override {
    if (depth_ == 0) {
      visitedAny_ = true;
      columns_.setList(row_, field.name, value);
    } else {
      array(field.name, value);
    }
  }

  void visitValue(
      const MetadataField<std::vector<std::string>>& field,
      const std::vector<std::string>& value) override {
    array(field.name, value);
  }

  void visitValue(
      const MetadataField<InputShapes>& field,
      const InputShapes& value) override {
    array(field.name, value);
  }

  void visitValue(const MetadataField<RawJson>& field, const RawJson& value)
      override {
    appendKey(field.name);
    json_ += value.value;
  }

  // Same placeholder as JsonTypedMetadataVisitor, so the gap stays visible.
  void visitUnsupported(std::string_view name) override {
    appendKey(name);
    json_ += "\"<unsupported metadata type>\"";
  }

  void beginDict(std::string_view name) override {
    appendKey(name);
    json_ += '{';
    firstEntry_ = true;
    ++depth_;
  }

  void endDict() override {
    json_ += '}';
    firstEntry_ = false;
    --depth_;
  }

  template <typename T>
  void scalar(std::string_view name, T value) {
    if (depth_ == 0) {
      visitedAny_ = true;
      columns_.set(row_, name, value);
    } else {
      appendKey(name);
      appendJsonScalar(json_, value);
    }
  }

  template <typename T>
  void array(std::string_view name, const std::vector<T>& value) {
    appendKey(name);
    internal::JsonTypedMetadataVisitor::appendArray(json_, value);
  }

  void appendKey(std::string_view name) {
    visitedAny_ = true;
    if (!firstEntry_) {
      json_ += ", ";
    }
    firstEntry_ = false;
    fmt::format_to(std::back_inserter(json_), "\"{}\": ", name);
  }

  ColumnSet& columns_;
  size_t row_;
  std::string json_;
  bool firstEntry_{true};
  int depth_{0};
  bool visitedAny_{false};
};

} // namespace

const char* toString(RecordBatchColumnType type) {
  switch (type) {
    case RecordBatchColumnType::Int64:
      return "int64";
    case RecordBatchColumnType::UInt64:
      return "uint64";
    case RecordBatchColumnType::Float64:
      return "float64";
    case RecordBatchColumnType::Bool:
      return "bool";
    case RecordBatchColumnType::String:
      return "string";
  }
  return "unknown";
}

struct RecordBatchBuilder::State {
  struct Batch {
    size_t rows{0};
    ColumnSet core;
    ColumnSet metadata;
    ColumnSet counters;
  };

  struct Table {
    size_t rows{0};
    ColumnSet columns;
  };

  Table& table(std::string_view name) {
    auto it = tables.find(name);
    if (it == tables.end()) {
      it = tables.emplace(std::string{name}, Table{}).first;
    }
    return it->second;
  }

  std::unordered_set<const ITraceActivity*> skip;
  std::map<ActivityType, Batch> batches;
  std::map<std::string, Table, std::less<>> tables;
};

RecordBatchBuilder::RecordBatchBuilder(
    std::unordered_set<const ITraceActivity*> skip)
    : state_(std::make_unique<State>()) {
  state_->skip = std::move(skip);
}

RecordBatchBuilder::~RecordBatchBuilder() = default;

void RecordBatchBuilder::handleDeviceInfo(
    const DeviceInfo& info,
    int64_t time) {
  auto& table = state_->table("device_info");
  const size_t row = table.rows++;
  table.columns.set(row, "id", info.id);
  table.columns.set(row, "sort_index", info.sortIndex);
  table.columns.set(row, "name", std::string_view{info.name});
  table.columns.set(row, "label", std::string_view{info.label});
  table.columns.set(row, "timestamp_ns", time);
}

void RecordBatchBuilder::handleResourceInfo(
    const ResourceInfo& info,
    int64_t time) {
  auto& table = state_->table("resource_info");
  const size_t row = table.rows++;
  table.columns.set(row, "device_id", info.deviceId);
  table.columns.set(row, "id", info.id);
  table.columns.set(row, "sort_index", info.sortIndex);
  table.columns.set(row, "name", std::string_view{info.name});
  table.columns.set(
      row, "resource_type", static_cast<int64_t>(info.resourceType));
  table.columns.set(row, "timestamp_ns", time);
}

void RecordBatchBuilder::handleOverheadInfo(
    const OverheadInfo& info,
    int64_t time) {
  auto& table = state_->table("overhead_info");
  const size_t row = table.rows++;
  table.columns.set(row, "name", std::string_view{info.name});
  table.columns.set(row, "timestamp_ns", time);
}

void RecordBatchBuilder::handleTraceSpan(const TraceSpan& span) {
  auto& table = state_->table("trace_span");
  const size_t row = table.rows++;
  table.columns.set(row, "start_ns", span.startTime);
  table.columns.set(row, "end_ns", span.endTime);
  table.columns.set(row, "op_count", int64_t{span.opCount});
  table.columns.set(row, "iteration", int64_t{span.iteration});
  table.columns.set(row, "name", std::string_view{span.name});
  table.columns.set(row, "prefix", std::string_view{span.prefix});
}

void RecordBatchBuilder::handleActivity(const ITraceActivity& activity) {
  if (state_->skip.contains(&activity) ||
      activity.type() == ActivityType::GPU_USER_ANNOTATION) {
    return;
  }
  auto& [rows, core, metadata, counters] = state_->batches[activity.type()];
  const size_t row = rows++;
  core.set(row, "timestamp_ns", activity.timestamp());
  core.set(row, "duration_ns", activity.duration());
  core.set(row, "device_id", activity.deviceId());
  core.set(row, "resource_id", activity.resourceId());
  core.set(row, "thread_id", int64_t{activity.getThreadId()});
  core.set(row, "correlation_id", activity.correlationId());
  const auto* linked = activity.linkedActivity();
  core.set(row, "linked_correlation_id", linked ? linked->correlationId() : 0);
  core.set(row, "flow_id", activity.flowId());
  core.set(row, "flow_type", int64_t{activity.flowType()});
  core.set(row, "flow_start", activity.flowStart());
  core.set(row, "name", std::string_view{activity.name()});

  BatchMetadataVisitor visitor{metadata, row};
  activity.visitTypedMetadata(visitor);
  const auto json = visitor.visitedAny() ? std::move(visitor).json()
                                         : activity.metadataJson();
  if (!json.empty()) {
    core.set(row, "metadata_json", std::string_view{"{" + json + "}"});
  }

  for (const auto& [counter, value] : activity.counterValues()) {
    counters.set(row, counter, value);
  }
}

void RecordBatchBuilder::handleGenericActivity(
    const GenericTraceActivity& activity) {
  handleActivity(activity);
}

void RecordBatchBuilder::handleTraceStart(
    const std::unordered_map<std::string, std::string>& metadata,
    const std::string& device_properties) {
  auto& table = state_->table("trace_metadata");
  for (const auto& [key, value] : metadata) {
    const size_t row = table.rows++;
    table.columns.set(row, "key", std::string_view{key});
    table.columns.set(row, "value", std::string_view{value});
  }
  if (!device_properties.empty()) {
    auto& properties = state_->table("device_properties");
    properties.columns.set(
        properties.rows++,
        "json",
        std::string_view{"[" + device_properties + "]"});
  }
}

void RecordBatchBuilder::finalizeMemoryTrace(
    [[maybe_unused]] const std::string& path,
    [[maybe_unused]] const Config& config) {}

// Activities are converted as they arrive, so the buffers that own them aren't
// needed.
void RecordBatchBuilder::finalizeTrace(
    [[maybe_unused]] const Config& config,
    [[maybe_unused]] std::unique_ptr<ActivityBuffers> buffers,
    [[maybe_unused]] int64_t endTime) {}

TraceRecords RecordBatchBuilder::finish() && {
  TraceRecords records;
  for (auto& [type, batch] : state_->batches) {
    records.batches.push_back({
        .type = type,
        .rows = batch.rows,
        .core = std::move(batch.core).finish(batch.rows),
        .metadata = std::move(batch.metadata).finish(batch.rows),
        .counters = std::move(batch.counters).finish(batch.rows),
    });
  }
  for (auto& [name, table] : state_->tables) {
    if (table.rows == 0) {
      continue;
    }
    records.tables.push_back({
        .name = name,
        .rows = table.rows,
        .columns = std::move(table.columns).finish(table.rows),
    });
  }
  return records;
}

} // namespace libkineto
