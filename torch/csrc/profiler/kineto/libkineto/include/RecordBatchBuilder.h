/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "ActivityRecordBatch.h"
#include "output_base.h"

namespace libkineto {

// Builds the records clients take from a processed trace, converting each
// activity as it arrives.
class RecordBatchBuilder final : public ActivityLogger {
 public:
  // Leaves out `skip`, the CPU events the client transferred in, and the GPU
  // user annotations built from them.
  explicit RecordBatchBuilder(
      std::unordered_set<const ITraceActivity*> skip = {});
  ~RecordBatchBuilder() override;

  void handleDeviceInfo(const DeviceInfo& info, int64_t time) override;
  void handleResourceInfo(const ResourceInfo& info, int64_t time) override;
  void handleOverheadInfo(const OverheadInfo& info, int64_t time) override;
  void handleTraceSpan(const TraceSpan& span) override;
  void handleActivity(const ITraceActivity& activity) override;
  void handleGenericActivity(const GenericTraceActivity& activity) override;
  void handleTraceStart(
      const std::unordered_map<std::string, std::string>& metadata,
      const std::string& device_properties) override;
  void finalizeMemoryTrace(const std::string& path, const Config& config)
      override;
  void finalizeTrace(
      const Config& config,
      std::unique_ptr<ActivityBuffers> buffers,
      int64_t endTime) override;

  TraceRecords finish() &&;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace libkineto
