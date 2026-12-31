import test from "node:test";
import assert from "node:assert/strict";
import {
  buildTimelineTicks,
  buildVideoDetailRows,
  formatPercent,
  formatProbability,
  formatTimestamp,
  getVerdictPresentation,
  normalizeEvidenceFrame,
  shouldUseTenths,
} from "./resultFormatting.js";

test("formatTimestamp handles standard, long, tenths, and invalid values", () => {
  assert.equal(formatTimestamp(0), "00:00");
  assert.equal(formatTimestamp(65.9), "01:05");
  assert.equal(formatTimestamp(3661), "01:01:01");
  assert.equal(formatTimestamp(1.54, { showTenths: true }), "00:01.5");
  assert.equal(formatTimestamp(59.96, { showTenths: true }), "01:00.0");
  assert.equal(formatTimestamp(-1), "--:--");
  assert.equal(formatTimestamp(NaN), "--:--");
  assert.equal(formatTimestamp(null), "--:--");
});

test("buildTimelineTicks avoids duplicate labels on very short videos", () => {
  assert.deepEqual(buildTimelineTicks(0), []);
  assert.deepEqual(buildTimelineTicks(-5), []);

  const subSecond = buildTimelineTicks(0.8);
  assert.equal(subSecond.length, 3);
  assert.equal(new Set(subSecond.map((t) => t.label)).size, subSecond.length);
  assert.equal(subSecond[0].label, "00:00.0");
  assert.equal(subSecond[subSecond.length - 1].label, "00:00.8");

  const twoSec = buildTimelineTicks(2);
  assert.equal(new Set(twoSec.map((t) => t.label)).size, twoSec.length);
  assert.equal(twoSec[0].label, "00:00.0");
  assert.equal(twoSec[twoSec.length - 1].label, "00:02.0");

  const thirtySec = buildTimelineTicks(30);
  assert.equal(thirtySec[0].label, "00:00");
  assert.equal(thirtySec[thirtySec.length - 1].label, "00:30");
  assert.equal(new Set(thirtySec.map((t) => t.label)).size, thirtySec.length);
  assert.equal(shouldUseTenths(2), true);
  assert.equal(shouldUseTenths(15), false);
});

test("formatProbability and formatPercent handle finite and missing values", () => {
  assert.equal(formatProbability(0.56789), "0.5679");
  assert.equal(formatProbability(null), "—");
  assert.equal(formatPercent(0.8234), "82.34%");
  assert.equal(formatPercent(undefined), "—");
});

test("getVerdictPresentation reflects REAL, FAKE, partial, insufficient, and error honestly", () => {
  const realVerdict = getVerdictPresentation({
    aggregation_status: "success",
    predicted_label: "REAL",
    threshold: 0.7,
    confidence: 0.84,
    stats: { average_real_probability: 0.84, average_fake_probability: 0.16 },
    summary: { total_sampled_frames: 10, successful_frames: 10, failed_frames: 0 },
  });
  assert.equal(realVerdict.variant, "real");
  assert.equal(realVerdict.label, "REAL");
  assert.match(realVerdict.description, /not certainty/i);

  const fakeVerdict = getVerdictPresentation({
    aggregation_status: "partial",
    predicted_label: "FAKE",
    threshold: 0.7,
    confidence: 0.76,
    stats: { average_real_probability: 0.24, average_fake_probability: 0.76 },
    summary: { total_sampled_frames: 10, successful_frames: 8, failed_frames: 2 },
  });
  assert.equal(fakeVerdict.variant, "fake");
  assert.equal(fakeVerdict.badge, "Partial Result");
  assert.equal(fakeVerdict.badgeVariant, "warn");
  assert.match(fakeVerdict.description, /0\.2400/);
  assert.match(fakeVerdict.description, /not certainty/i);

  const insufficient = getVerdictPresentation({
    aggregation_status: "insufficient_data",
    predicted_label: null,
    threshold: 0.7,
    summary: { total_sampled_frames: 10, successful_frames: 0, failed_frames: 10 },
  });
  assert.equal(insufficient.variant, "warn");
  assert.equal(insufficient.label, "Insufficient Usable Data");

  const failed = getVerdictPresentation(null, {
    phase: "error",
    errorMessage: "Backend unreachable.",
  });
  assert.equal(failed.variant, "error");
  assert.equal(failed.label, "Analysis Failed");
  assert.equal(failed.description, "Backend unreachable.");

  const running = getVerdictPresentation(null, { isAnalyzing: true, phase: "detecting" });
  assert.equal(running.variant, "loading");

  const idle = getVerdictPresentation(null);
  assert.equal(idle.variant, "neutral");
});

test("normalizeEvidenceFrame preserves metadata and marks missing/failed frames cleanly", () => {
  const suspicious = normalizeEvidenceFrame(
    {
      frame_index: 4,
      timestamp_seconds: 2.2,
      input_source: "face_crop",
      face_detected: true,
      fake_probability: 0.85,
      real_probability: 0.15,
      predicted_label: "FAKE",
      confidence: 0.85,
      inference_status: "success",
      error: null,
    },
    0.7
  );
  assert.equal(suspicious.isSuspicious, true);
  assert.equal(suspicious.sourceLabel, "Face crop");
  assert.equal(suspicious.failed, false);

  const fallbackReal = normalizeEvidenceFrame(
    {
      frame_index: 0,
      timestamp_seconds: 0,
      input_source: "full_frame_fallback",
      face_detected: false,
      fake_probability: 0.12,
      real_probability: 0.88,
      predicted_label: "REAL",
      confidence: 0.88,
      inference_status: "success",
    },
    0.7
  );
  assert.equal(fallbackReal.isSuspicious, false);
  assert.equal(fallbackReal.sourceLabel, "Full-frame fallback");

  const failed = normalizeEvidenceFrame({
    frame_index: 6,
    timestamp_seconds: 3.3,
    input_source: "full_frame_fallback",
    face_detected: false,
    inference_status: "error",
    error: "Decode failure",
  });
  assert.equal(failed.failed, true);
  assert.equal(failed.fakeProbability, null);
  assert.equal(failed.isSuspicious, false);
  assert.equal(failed.error, "Decode failure");

  assert.equal(normalizeEvidenceFrame(null), null);
});

test("buildVideoDetailRows includes only available fields and handles missing metadata", () => {
  const empty = buildVideoDetailRows();
  assert.deepEqual(empty.rows, []);
  assert.equal(empty.hasBackendMetadata, false);

  const sparse = buildVideoDetailRows({
    videoFile: { name: "clip.mp4" },
    detectionResult: {
      video_metadata: {
        filename: "clip.mp4",
        duration_seconds: null,
        fps: 0,
        total_frames: 0,
        width: 0,
        height: 0,
        resolution: "0x0",
        codec: null,
      },
      summary: {
        total_sampled_frames: 10,
        successful_frames: 10,
        failed_frames: 0,
      },
    },
  });
  const sparseLabels = sparse.rows.map((r) => r.label);
  assert.deepEqual(sparseLabels, ["File Name", "Sampled Frames", "Successfully Processed"]);

  const full = buildVideoDetailRows({
    uploadResult: { original_filename: "sample_talk.mp4" },
    detectionResult: {
      video_metadata: {
        filename: "stored.mp4",
        duration_seconds: 12.4,
        fps: 30,
        total_frames: 372,
        width: 1280,
        height: 720,
        resolution: "1280x720",
        codec: "avc1",
      },
      summary: {
        total_sampled_frames: 10,
        successful_frames: 9,
        failed_frames: 1,
        successful_face_crop_frames: 8,
        successful_fallback_frames: 1,
      },
    },
  });
  const map = Object.fromEntries(full.rows.map((r) => [r.label, r.value]));
  assert.equal(map["File Name"], "sample_talk.mp4");
  assert.equal(map["Duration"], "00:12");
  assert.equal(map["Resolution"], "1280 × 720");
  assert.equal(map["Frame Rate"], "30.00 FPS");
  assert.equal(map["Codec"], "AVC1");
  assert.equal(map["Total Frames"], "372");
  assert.equal(map["Sampled Frames"], "10");
  assert.equal(map["Successfully Processed"], "9 (1 failed)");
  assert.equal(map["Face Crop / Fallback"], "8 / 1");
});
