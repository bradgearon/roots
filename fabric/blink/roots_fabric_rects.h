// Roots experimental GPU raster command compiler.
// Included only by Chromium's raster_decoder.cc. Existing Skia surface owns
// GPU synchronization and color management. No CUDA dependency.
#ifndef ROOTS_FABRIC_RECTS_H_
#define ROOTS_FABRIC_RECTS_H_
#include <cmath>
#include <optional>
#include "base/trace_event/trace_event.h"
#include "cc/paint/paint_op.h"
#include "third_party/skia/include/core/SkCanvas.h"
#include "third_party/skia/include/core/SkMatrix.h"
#include "third_party/skia/include/core/SkPaint.h"

namespace roots_fabric {
class RectCompiler {
 public:
  explicit RectCompiler(bool enabled);
  ~RectCompiler();
  RectCompiler(const RectCompiler&) = delete;
  RectCompiler& operator=(const RectCompiler&) = delete;
  // Call Finish on all normal exits and before decoder error returns.
  // Do not issue graphics work from a destructor on an error path.
  void Submit(const cc::PaintOp& op, SkCanvas* canvas,
              const cc::PlaybackParams& params) {
    ++ops_;
    if (!enabled_) {
      op.Raster(canvas, params);
      return;
    }
    if (op.GetType() != cc::PaintOpType::kDrawRect) {
      Flush(canvas, params);
      op.Raster(canvas, params);
      return;
    }
    ++rects_;
    const auto& rect = static_cast<const cc::DrawRectOp&>(op);
    if (!Eligible(rect, canvas)) {
      Flush(canvas, params);
      op.Raster(canvas, params);
      return;
    }
    ++eligible_;
    if (pending_ && count_ < 128 &&
        pending_->flags.getColor4f() == rect.flags.getColor4f()) {
      SkRect joined;
      if (Join(pending_->rect, rect.rect, &joined)) {
        pending_->rect = joined;
        ++count_;
        ++eliminated_;
        return;
      }
    }
    Flush(canvas, params);
    pending_.emplace(rect.rect, rect.flags);
    count_ = 1;
  }
  void Finish(SkCanvas* canvas, const cc::PlaybackParams& params) {
    if (enabled_) Flush(canvas, params);
    if (ops_) {
      TRACE_EVENT_INSTANT("gpu", "RootsFabric.Batch",
                          "enabled", enabled_, "ops", ops_, "rects", rects_,
                          "eligible", eligible_, "eliminated", eliminated_);
      if (enabled_) {
        TRACE_EVENT_INSTANT("gpu", "RootsFabric.Rejections",
                            "aa", rejected_aa_, "paint", rejected_paint_,
                            "color", rejected_color_, "transform", rejected_transform_,
                            "geometry", rejected_geometry_);
      }
    }
    ops_ = rects_ = eligible_ = eliminated_ = 0;
    rejected_aa_ = rejected_paint_ = rejected_color_ = 0;
    rejected_transform_ = rejected_geometry_ = 0;
  }
 private:
  static bool Integral(float x) {
    return std::isfinite(x) && std::abs(x) <= 1048576.f &&
           std::floor(x) == x;
  }
  bool Eligible(const cc::DrawRectOp& op, SkCanvas* canvas) {
    const auto& f = op.flags;
    // Restrict to plain SDR opaque fills. Use original flags for output.
    if (f.isAntiAlias()) {
      ++rejected_aa_;
      return false;
    }
    if (static_cast<SkPaint::Style>(f.getStyle()) != SkPaint::kFill_Style ||
        f.getBlendMode() != SkBlendMode::kSrcOver ||
        f.isDither() || f.getLooper() ||
        f.getShader() || f.getColorFilter() || f.getImageFilter() ||
        f.getPathEffect()) {
      ++rejected_paint_;
      return false;
    }
    const auto c = f.getColor4f();
    if (!(c.fA == 1.f && c.fR >= 0.f && c.fR <= 1.f &&
          c.fG >= 0.f && c.fG <= 1.f && c.fB >= 0.f && c.fB <= 1.f)) {
      ++rejected_color_;
      return false;
    }
    // No fractional edges or perspective, scale or rotated geometry.
    const SkMatrix m = canvas->getLocalToDevice().asM33();
    if (!m.isTranslate() || !Integral(m.getTranslateX()) ||
        !Integral(m.getTranslateY()) || !canvas->isClipRect()) {
      ++rejected_transform_;
      return false;
    }
    const auto& r = op.rect;
    const bool ok = !r.isEmpty() && Integral(r.left()) && Integral(r.top()) &&
                    Integral(r.right()) && Integral(r.bottom());
    if (!ok) ++rejected_geometry_;
    return ok;
  }
  static bool Join(const SkRect& a, const SkRect& b, SkRect* out) {
    // Only touching, non-overlapping rectangles with one complete shared
    // edge. Never reorder operations or bridge a gap.
    if (a.top() == b.top() && a.bottom() == b.bottom() &&
        (a.right() == b.left() || b.right() == a.left())) {
      *out = SkRect::MakeLTRB(a.left() < b.left() ? a.left() : b.left(),
                             a.top(),
                             a.right() > b.right() ? a.right() : b.right(),
                             a.bottom());
      return true;
    }
    if (a.left() == b.left() && a.right() == b.right() &&
        (a.bottom() == b.top() || b.bottom() == a.top())) {
      *out = SkRect::MakeLTRB(a.left(),
                             a.top() < b.top() ? a.top() : b.top(),
                             a.right(),
                             a.bottom() > b.bottom() ? a.bottom() : b.bottom());
      return true;
    }
    return false;
  }
  void Flush(SkCanvas* canvas, const cc::PlaybackParams& params) {
    if (!pending_) return;
    if (count_ > 1) {
      TRACE_EVENT_INSTANT("gpu", "RootsFabric.FusedRects", "input_ops", count_);
      static_cast<const cc::PaintOp&>(*pending_).Raster(canvas, params);
    } else {
      static_cast<const cc::PaintOp&>(*pending_).Raster(canvas, params);
    }
    pending_.reset();
    count_ = 0;
  }
  const bool enabled_;
  std::optional<cc::DrawRectOp> pending_;
  unsigned count_ = 0;
  unsigned ops_ = 0, rects_ = 0, eligible_ = 0, eliminated_ = 0;
  unsigned rejected_aa_ = 0, rejected_paint_ = 0, rejected_color_ = 0;
  unsigned rejected_transform_ = 0, rejected_geometry_ = 0;
};
}  // namespace roots_fabric
#endif
