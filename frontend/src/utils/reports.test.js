import test from "node:test";
import assert from "node:assert/strict";
import {
  REPORT_DISCLAIMER,
  REPORT_SCHEMA_VERSION,
  buildReportFilename,
  buildReportPayload,
  buildSystemStatusSummary,
  filterHistoryItems,
  getHistoryEntryStatus,
  sanitizeReportStem,
  upsertHistoryEntry,
} from "./reports.js";

test("upsertHistoryEntry prevents duplicate entries when retrying the same videoId", () => {
  const first = { id: "vid-1", videoId: "vid-1", originalFilename: "a.mp4", status: "failed" };
  const second = { id: "vid-2", videoId: "vid-2", originalFilename: "b.mp4", status: "success" };
  const retryFirst = { id: "vid-1", videoId: "vid-1", originalFilename: "a.mp4", status: "success" };

  const after1 = upsertHistoryEntry([], first);
  const after2 = upsertHistoryEntry(after1, second);
  const afterRetry = upsertHistoryEntry(after2, retryFirst);

  assert.equal(afterRetry.length, 2);
  assert.equal(afterRetry[0].videoId, "vid-1");
  assert.equal(afterRetry[0].status, "success");
  assert.equal(afterRetry[1].videoId, "vid-2");
});

test("filterHistoryItems handles empty list, filename search, and verdict filters", () => {
  assert.deepEqual(filterHistoryItems([], { query: "test", verdictFilter: "REAL" }), []);

  const items = [
    {
      id: "1",
      originalFilename: "interview_real.mp4",
      status: "success",
      result: { predicted_label: "REAL", aggregation_status: "success" },
    },
    {
      id: "2",
      originalFilename: "news_clip_fake.mp4",
      status: "partial",
      result: { predicted_label: "FAKE", aggregation_status: "partial" },
    },
    {
      id: "3",
      originalFilename: "corrupt_clip.mp4",
      status: "failed",
      errorMessage: "Unreadable video",
      result: null,
    },
  ];

  assert.equal(filterHistoryItems(items, { query: "NEWS" }).length, 1);
  assert.equal(filterHistoryItems(items, { verdictFilter: "REAL" }).length, 1);
  assert.equal(filterHistoryItems(items, { verdictFilter: "FAKE" }).length, 1);
  assert.equal(filterHistoryItems(items, { verdictFilter: "partial" }).length, 1);
  assert.equal(filterHistoryItems(items, { verdictFilter: "failed" }).length, 1);
  assert.equal(filterHistoryItems(items, { query: "missing" }).length, 0);
  assert.equal(getHistoryEntryStatus(items[1]), "partial");
  assert.equal(getHistoryEntryStatus(items[2]), "failed");
});

test("buildReportFilename sanitizes names cleanly", () => {
  assert.equal(sanitizeReportStem("My Clip (Final)!.MP4"), "my_clip_final");
  assert.equal(sanitizeReportStem("..."), "analysis");

  const name = buildReportFilename({
    originalFilename: "Statement Clip #1.mp4",
    completedAt: Date.UTC(2026, 11, 31, 10, 0, 0),
  });
  assert.equal(name, "realreel_report_statement_clip_1_2026-12-31.json");
});

test("buildReportPayload preserves backend fields and handles failed/sparse entries honestly", () => {
  assert.equal(buildReportPayload(null), null);

  const failedReport = buildReportPayload(
    {
      id: "f1",
      videoId: null,
      originalFilename: "broken.mp4",
      completedAt: Date.UTC(2026, 11, 31, 12, 0, 0),
      status: "failed",
      errorMessage: "Upload failed",
      result: null,
    },
    { generatedAt: new Date("2026-12-31T12:05:00.000Z") }
  );

  assert.equal(failedReport.report_schema, REPORT_SCHEMA_VERSION);
  assert.equal(failedReport.disclaimer, REPORT_DISCLAIMER);
  assert.equal(failedReport.processing_status, "failed");
  assert.equal(failedReport.verdict.predicted_label, null);
  assert.equal(failedReport.probabilities, null);
  assert.equal(failedReport.video_metadata, null);
  assert.equal(failedReport.suspicious_intervals.count, 0);
  assert.equal(failedReport.error, "Upload failed");

  const fullReport = buildReportPayload({
    id: "v-10",
    videoId: "v-10",
    originalFilename: "clip.mp4",
    completedAt: Date.UTC(2026, 11, 31, 12, 0, 0),
    status: "success",
    result: {
      video_id: "v-10",
      aggregation_status: "success",
      aggregation_method: "average_real_probability",
      threshold: 0.7,
      predicted_label: "FAKE",
      confidence: 0.81,
      stats: {
        average_real_probability: 0.19,
        average_fake_probability: 0.81,
        min_real_probability: 0.05,
        max_real_probability: 0.34,
      },
      summary: { total_sampled_frames: 2, successful_frames: 2, failed_frames: 0 },
      failed_errors: [],
      frames: [{ frame_index: 0, timestamp_seconds: 0 }],
      estimated_suspicious_intervals: [
        { start_time_seconds: 0, end_time_seconds: 1.1, duration_seconds: 1.1 },
      ],
      localization_method: "heuristic_frame_score_grouping",
      localization_warning: "Estimated suspicious intervals; not ground-truth-validated.",
      video_metadata: { duration_seconds: 10, resolution: "640x480", fps: 25, total_frames: 250 },
    },
  });

  assert.equal(fullReport.verdict.predicted_label, "FAKE");
  assert.equal(fullReport.probabilities.average_real_probability, 0.19);
  assert.equal(fullReport.suspicious_intervals.count, 1);
  assert.equal(fullReport.frames.length, 1);
});

test("buildSystemStatusSummary marks missing fields Unavailable and never invents metrics", () => {
  const offline = buildSystemStatusSummary({
    healthState: "offline",
    healthData: null,
    healthError: "Connection refused",
    lastSuccessAt: null,
    lastCheckedAt: Date.UTC(2026, 11, 31, 12, 0, 0),
  });
  const offlineMap = Object.fromEntries(offline.cards.map((c) => [c.label, c.value]));
  assert.equal(offlineMap["Backend Connectivity"], "Offline");
  assert.equal(offlineMap["EfficientNet-B0"], "Unavailable");
  assert.equal(offlineMap["Inference Device"], "Unavailable");
  assert.equal(offlineMap["Last Successful Check"], "None yet");

  const online = buildSystemStatusSummary({
    healthState: "degraded",
    healthData: {
      status: "degraded",
      phase: "9",
      modality: "video-only",
      model_loaded: true,
      face_detector_initialized: false,
      device: "cpu",
      warnings: ["Detector missing"],
      face_detector_status: { error: "ONNX not found" },
    },
    lastSuccessAt: Date.UTC(2026, 11, 31, 12, 0, 0),
  });
  const onlineMap = Object.fromEntries(online.cards.map((c) => [c.label, c.value]));
  assert.equal(onlineMap["Backend Connectivity"], "Online (Degraded)");
  assert.equal(onlineMap["EfficientNet-B0"], "Loaded");
  assert.equal(onlineMap["YuNet Face Detector"], "Not initialized");
  assert.equal(onlineMap["Detection Route"], "Unavailable");
  assert.equal(online.warnings.length, 2);
});
