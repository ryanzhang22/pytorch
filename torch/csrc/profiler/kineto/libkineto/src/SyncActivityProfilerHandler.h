/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <memory>

#include "ActivityRecordBatch.h"
#include "ActivityTraceInterface.h"
#include "GenericActivityProfiler.h"

namespace KINETO_NAMESPACE {

class Config;

class SyncActivityProfilerHandler {
 public:
  explicit SyncActivityProfilerHandler(GenericActivityProfiler& profiler);
  SyncActivityProfilerHandler(const SyncActivityProfilerHandler&) = delete;
  SyncActivityProfilerHandler& operator=(const SyncActivityProfilerHandler&) =
      delete;
  SyncActivityProfilerHandler(SyncActivityProfilerHandler&&) = delete;
  SyncActivityProfilerHandler& operator=(SyncActivityProfilerHandler&&) =
      delete;
  ~SyncActivityProfilerHandler() = default;

  void prepareTrace(const Config& config);
  void toggleCollectionDynamic(const bool enable);
  void startTrace();
  std::unique_ptr<ActivityTraceInterface> stopTrace();
  TraceRecords takeRecords();
  void cancel();

  [[nodiscard]] bool isSyncActive() const {
    return active_;
  }

 private:
  GenericActivityProfiler& profiler_;
  std::atomic<bool> active_{false};
  TraceRecords records_;
};
} // namespace KINETO_NAMESPACE
