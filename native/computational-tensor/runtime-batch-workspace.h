#pragma once
// Runtime-only shared prefill storage. No packed format or encoder ABI change.
#include <cstddef>
#include <memory>
namespace roots::rct::assembly {
struct BatchWorkspace;
struct PackedBuildUpload;
// Bound to one Whole construction on its host thread. Each fused-direct
// matrix takes a strong reference. No construction context on decode threads.
class BatchBuildScope {
    std::shared_ptr<BatchWorkspace> previous_,current_;
    std::shared_ptr<PackedBuildUpload> previous_upload_;
    bool previous_upload_enabled_=false;
public:
    explicit BatchBuildScope(std::shared_ptr<BatchWorkspace>& owner);
    ~BatchBuildScope();
    BatchBuildScope(const BatchBuildScope&)=delete;
    BatchBuildScope& operator=(const BatchBuildScope&)=delete;
};
std::size_t batch_workspace_bytes(const std::shared_ptr<BatchWorkspace>& owner) noexcept;
}
