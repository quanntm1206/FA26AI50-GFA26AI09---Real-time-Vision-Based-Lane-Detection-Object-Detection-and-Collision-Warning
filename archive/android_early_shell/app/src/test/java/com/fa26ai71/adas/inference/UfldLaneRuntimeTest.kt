package com.fa26ai71.adas.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class UfldLaneRuntimeTest {
    @Test
    fun `decoder restores a confident lane to original camera coordinates`() {
        val logits = FloatArray(UfldLaneDecoder.OUTPUT_SIZE) { -20.0f }
        for (row in 0 until UfldLaneDecoder.ROWS) {
            for (lane in 0 until UfldLaneDecoder.LANES) {
                logits[UfldLaneDecoder.index(UfldLaneDecoder.GRIDING_NUM, row, lane)] = 20.0f
            }
            logits[UfldLaneDecoder.index(UfldLaneDecoder.GRIDING_NUM, row, 1)] = -20.0f
            logits[UfldLaneDecoder.index(99, row, 1)] = 20.0f
        }
        val geometry = CameraFrameGeometry(
            sourceWidth = 1280,
            sourceHeight = 720,
            cropLeft = 0,
            cropTop = 0,
            cropRight = 1280,
            cropBottom = 720,
            rotationDegrees = 0,
            modelWidth = 800,
            modelHeight = 288,
        )

        val lanes = UfldLaneDecoder.decode(logits, geometry)

        assertEquals(1, lanes.size)
        assertEquals(18, lanes.single().size)
        assertTrue(lanes.single().all { it.x in 620.0..660.0 })
    }

    @Test
    fun `no-lane class suppresses lane output`() {
        val logits = FloatArray(UfldLaneDecoder.OUTPUT_SIZE) { -20.0f }
        for (row in 0 until UfldLaneDecoder.ROWS) {
            for (lane in 0 until UfldLaneDecoder.LANES) {
                logits[UfldLaneDecoder.index(UfldLaneDecoder.GRIDING_NUM, row, lane)] = 20.0f
            }
        }

        assertTrue(UfldLaneDecoder.decode(logits, CameraFrameGeometry.identity()).isEmpty())
    }

    @Test
    fun `coordinate transform round trips all camera rotations`() {
        for (rotation in listOf(0, 90, 180, 270)) {
            val geometry = CameraFrameGeometry(
                sourceWidth = 1280,
                sourceHeight = 720,
                cropLeft = 16,
                cropTop = 24,
                cropRight = 1264,
                cropBottom = 704,
                rotationDegrees = rotation,
                modelWidth = 800,
                modelHeight = 288,
            )
            val original = LanePoint(640.0, 360.0)

            val restored = geometry.modelToOriginal(geometry.originalToModel(original))

            assertEquals(original.x, restored.x, 1e-9)
            assertEquals(original.y, restored.y, 1e-9)
        }
    }
}
