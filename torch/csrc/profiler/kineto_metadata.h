#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <c10/util/ArrayRef.h>
#include <torch/csrc/profiler/api.h>
#include <torch/csrc/profiler/collection.h>

#ifdef USE_KINETO
namespace libkineto {
class RecordBatchBuilder;
} // namespace libkineto
#endif // USE_KINETO

namespace torch::autograd::profiler {

// Annotate the libkineto activity backing each Result with typed metadata
// (input shapes, call stacks, allocation sizes, ...). When
// Kineto is disabled the metadata annotation is a no-op.
void addTensorboardFields(
    const std::shared_ptr<torch::profiler::impl::Result>& result,
    c10::ArrayRef<std::string> module_hierarchy,
    c10::ArrayRef<std::string> stack);

void addGenericMetadata(
    std::shared_ptr<torch::profiler::impl::Result>& result,
    const torch::profiler::impl::ProfilerConfig* config);

#ifdef USE_KINETO
// Adds `result` to the client's CPU records, with the metadata
// addTensorboardFields and addGenericMetadata attach. Events Kineto collected
// are left out.
void addCpuRecord(
    libkineto::RecordBatchBuilder& builder,
    const std::shared_ptr<torch::profiler::impl::Result>& result,
    c10::ArrayRef<std::string> module_hierarchy,
    c10::ArrayRef<std::string> stack,
    const torch::profiler::impl::ProfilerConfig& config);

// The same, with the metadata addTraceMetadata attaches.
void addTraceOnlyCpuRecord(
    libkineto::RecordBatchBuilder& builder,
    const std::shared_ptr<torch::profiler::impl::Result>& result,
    const torch::profiler::impl::ProfilerConfig& config);
#endif // USE_KINETO

// Lightweight metadata pass for trace_only mode: annotates Kineto activities
// with the same metadata as materializeOpEvents but without creating
// KinetoEvent wrappers or building eventTree.
void addTraceMetadata(
    std::vector<std::shared_ptr<torch::profiler::impl::Result>>& events,
    const torch::profiler::impl::ProfilerConfig& config,
    int64_t trace_end_ns);

} // namespace torch::autograd::profiler
