package com.fa26ai71.adas.proto

/**
 * The tracker contract [AdasPipeline] uses (app_fps_protocol_v1 amendment 29, extra `tracker`): [SimpleTracker] (`simple`, the default) and
 * [ByteTrackLite] (`bt`).
 */
interface ObjectTracker {
    /** One detector result: the tracks of this frame (the detected ones only). */
    fun update(detections: List<DetBox>): List<Track>

    /** Frame without detection (detector keyframes): the tracks of the last [update] moved by constant velocity, predicted = true. */
    fun predict(): List<Track>

    /** Forget every track and restart the id counters. */
    fun clear()
}
