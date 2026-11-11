package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SimpleTrackerTest {
    @Test
    fun assignsStableIdsAndAgesOut() {
        val tr = SimpleTracker(iouThresh = 0.3f, maxAge = 2)
        val a = DetBox(10f, 10f, 50f, 50f, 0.9f, 0, "car")
        val t1 = tr.update(listOf(a))
        assertEquals(1, t1.size)
        val id = t1[0].id
        val a2 = DetBox(12f, 12f, 52f, 52f, 0.9f, 0, "car")
        val t2 = tr.update(listOf(a2))
        assertEquals(id, t2[0].id)
        tr.update(emptyList())
        tr.update(emptyList())
        val t3 = tr.update(emptyList())
        assertTrue(t3.none { it.id == id })
    }

    @Test
    fun missedTrackIsNotOutputButKeepsItsIdWhenSeenAgain() {
        // a car that is not detected in a frame must not be drawn / ranged with its old (frozen) box,
        // but a detection gap of 1-2 frames keeps the same id
        val tr = SimpleTracker(iouThresh = 0.3f, maxAge = 5)
        val id = tr.update(listOf(DetBox(10f, 10f, 50f, 50f, 0.9f, 0, "car"))).single().id
        assertTrue(tr.update(emptyList()).isEmpty())
        val other = DetBox(300f, 10f, 340f, 50f, 0.9f, 0, "car")
        assertEquals(listOf(other), tr.update(listOf(other)).map { it.box })
        val back = tr.update(listOf(DetBox(13f, 12f, 53f, 52f, 0.9f, 0, "car"), other))
        assertEquals(2, back.size)
        assertTrue(back.all { it.age == 0 })
        assertEquals(id, back.first { it.box.x1 == 13f }.id)
    }

    // app_fps_protocol_v1 amendment 1: boxes on frames where the detector is skipped (display / association only)
    private fun car(x: Float) = DetBox(x, 10f, x + 40f, 50f, 0.9f, 0, "car")

    @Test
    fun predictMovesBoxByVelocity() {
        val tr = SimpleTracker(iouThresh = 0.3f, maxAge = 5, maxPredictFrames = 2)
        tr.update(listOf(car(10f)))
        val id = tr.update(listOf(car(20f))).single().id        // +10 px / frame (first velocity sample, EMA seeds with it)
        val p = tr.predict().single()
        assertEquals(id, p.id)
        assertTrue(p.predicted)
        assertEquals(30f, p.box.x1, 1e-4f)
        assertEquals(40f, p.box.w, 1e-4f)
        assertEquals(2, p.hits)                                    // a prediction is not a hit
    }

    @Test
    fun predictionStopsAfterMaxFrames() {
        val tr = SimpleTracker(iouThresh = 0.3f, maxAge = 5, maxPredictFrames = 2)
        tr.update(listOf(car(10f)))
        tr.update(listOf(car(20f)))
        assertEquals(1, tr.predict().size)
        assertEquals(1, tr.predict().size)
        assertTrue(tr.predict().isEmpty())
    }

    @Test
    fun updateAfterPredictKeepsId() {
        val tr = SimpleTracker(iouThresh = 0.3f, maxAge = 5, maxPredictFrames = 2)
        tr.update(listOf(car(10f)))
        val id = tr.update(listOf(car(20f))).single().id
        tr.predict()
        tr.predict()
        val back = tr.update(listOf(car(42f))).single()           // overlaps the predicted box (50), not the last real one (20) alone
        assertEquals(id, back.id)
        assertTrue(!back.predicted)
        assertEquals(0, back.age)
    }
}
