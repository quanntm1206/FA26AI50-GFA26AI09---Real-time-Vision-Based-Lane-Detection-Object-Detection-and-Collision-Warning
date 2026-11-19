package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class VehicleTypeTrackVoterTest {
    private fun voter(): VehicleTypeTrackVoter {
        // Classifier is unused when injecting decisions via updateWithDecision.
        val manifest = VehicleTypeManifest(
            imgsz = 224,
            heads = mapOf(
                "car" to VehicleTypeHeadSpec("vt_car_224.onnx", "a".repeat(64), listOf("low", "minibus_van", "pickup", "tall")),
            ),
            minBoxHeightPx = 48.0,
            minConfidence = mapOf("car" to 0.7),
            outputLabelMap = emptyMap(),
            preprocess = "crop_v1",
        )
        val clf = VehicleTypeClassifier(emptyMap(), manifest)
        return VehicleTypeTrackVoter(clf, classifyEvery = 5, stableAfter = 3, forgetAfter = 60)
    }

    @Test
    fun agreeStopResetForget() {
        val v = voter()
        val d = VehicleTypeDecide.Decision("low", 0.9, "m")

        // Appearance 1: classify.
        assertEquals("low", v.updateWithDecision("1", "car", d)!!.label)
        // Appearances 2..5: schedule skips; injected tall is ignored.
        assertEquals("low", v.updateWithDecision("1", "car", VehicleTypeDecide.Decision("tall", 0.95, "m"))!!.label)
        repeat(3) { v.updateWithDecision("1", "car", null) }
        // Appearance 6: second classify.
        assertEquals("low", v.updateWithDecision("1", "car", d)!!.label)
        repeat(4) { v.updateWithDecision("1", "car", null) }
        // Appearance 11: third agreeing → stable.
        assertEquals("low", v.updateWithDecision("1", "car", d)!!.label)
        // Next classify slot would be appearance 16, but stable → tall ignored.
        repeat(5) { v.updateWithDecision("1", "car", VehicleTypeDecide.Decision("tall", 0.99, "m")) }
        val afterStable = v.updateWithDecision("1", "car", VehicleTypeDecide.Decision("tall", 0.99, "m"))
        assertEquals("low", afterStable!!.label)

        // Detector class change resets.
        val reset = v.updateWithDecision("1", "truck", VehicleTypeDecide.Decision("work_van", 0.8, "m"))
        assertEquals("work_van", reset!!.label)

        // Forget after 60 unseen frames.
        val v2 = voter()
        v2.updateWithDecision("a", "car", d)
        repeat(61) { v2.updateWithDecision("b", "car", d) }
        // track a forgotten; fresh classify on a again.
        val again = v2.updateWithDecision("a", "car", VehicleTypeDecide.Decision("tall", 0.91, "m"))
        assertEquals("tall", again!!.label)
    }

    @Test
    fun largestSumWins() {
        val v = voter()
        v.updateWithDecision("1", "car", VehicleTypeDecide.Decision("low", 0.8, "m"))
        repeat(4) { v.updateWithDecision("1", "car", null) }
        v.updateWithDecision("1", "car", VehicleTypeDecide.Decision("tall", 0.9, "m"))
        repeat(4) { v.updateWithDecision("1", "car", null) }
        val out = v.updateWithDecision("1", "car", VehicleTypeDecide.Decision("tall", 0.9, "m"))
        // sums: low=0.8, tall=1.8 → tall; mean conf of tall = 0.9
        assertEquals("tall", out!!.label)
        assertEquals(0.9, out.confidence, 1e-9)
        assertNull(v.updateWithDecision("1", "bus", VehicleTypeDecide.Decision("low", 0.9, "m")))
    }
}
