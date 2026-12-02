/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ActivityType.h"

namespace libkineto {

enum class RecordBatchColumnType : uint8_t {
  Int64,
  UInt64,
  Float64,
  Bool,
  String,
};

// Numeric types are named after their numpy dtypes.
const char* toString(RecordBatchColumnType type);

// A column of native-endian values that Python can view with np.frombuffer.
// `valid` holds one byte per row, or is empty when every row is valid. A list
// column has rows + 1 `offsets`, counted in values: row i holds values
// offsets[i] to offsets[i + 1]. Other columns have no offsets and hold one
// value per row.
struct RecordBatchColumn {
  std::string name;
  RecordBatchColumnType type{RecordBatchColumnType::Int64};
  std::vector<uint8_t> data;
  std::vector<uint8_t> valid;
  std::vector<int64_t> offsets;
  std::vector<std::string> dictionary;
};

// All activities of one ActivityType, in input order.
//
// core: timestamp_ns, duration_ns, device_id, resource_id, thread_id,
// correlation_id, linked_correlation_id (0 when there is no linked activity),
// flow_id and flow_type (Int64); flow_start (Bool); name (String); and
// metadata_json (String), a JSON object holding the metadata that has no
// column below, valid only on rows that have such metadata.
//
// metadata: one column per (name, type) of the top-level scalar and integer
// list fields that visitTypedMetadata() emits, so new fields need no change
// here. String lists, shapes, RawJson and nested dicts go to metadata_json.
// Activities that emit no typed metadata keep their metadataJson() there
// instead.
//
// counters: one Float64 column per counterValues() name.
struct ActivityRecordBatch {
  ActivityType type;
  size_t rows{0};
  std::vector<RecordBatchColumn> core;
  std::vector<RecordBatchColumn> metadata;
  std::vector<RecordBatchColumn> counters;
};

// Trace-level data, one row per entry:
//
// device_info: id, sort_index, timestamp_ns (Int64); name, label (String).
// resource_info: device_id, id, sort_index, resource_type, timestamp_ns
// (Int64); name (String).
// overhead_info: timestamp_ns (Int64); name (String).
// trace_metadata: key, value (String). Values are JSON text.
// device_properties: json (String), one row holding a JSON array.
// trace_span: start_ns, end_ns, op_count, iteration (Int64); name, prefix
// (String).
struct RecordTable {
  std::string name;
  size_t rows{0};
  std::vector<RecordBatchColumn> columns;
};

struct TraceRecords {
  std::vector<ActivityRecordBatch> batches;
  std::vector<RecordTable> tables;
};

} // namespace libkineto
