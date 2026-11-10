package com.fa26ai71.adas.marking

import android.graphics.Bitmap
import android.graphics.Rect
import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.teach.Pt

/**
 * A lane network on the CULane-aspect [crop] of an upright frame. Contract shared by CLRNet and the row-anchor student:
 * lanes in frame pixels, each bottom -> top with >= 2 points, at most 4 lanes. Timings of the last [run] in ms.
 */
interface LaneRuntime {
    fun run(bitmap: Bitmap, crop: Rect, resizeMode: BenchResizeMode): List<List<Pt>>
    fun run(bitmap: Bitmap, crop: Rect): List<List<Pt>> = run(bitmap, crop, BenchResizeMode.ANDROID)
    val lastInferMs: Double
    val lastPreMs: Double
    val lastDecodeMs: Double
}
