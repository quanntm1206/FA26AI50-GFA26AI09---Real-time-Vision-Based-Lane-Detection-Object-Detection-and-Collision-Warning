package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets

class PcStreamGpsPipelineTest {
    @Test
    fun decoderSensorGpsUpdatesPipelineKalmanSpeed() {
        val prior = RangeSizePrior.fromJson(load("size_prior_v1.json"))
        val rule = SafeGapRule.fromJson(load("safe_gap_rule_v2.json"))
        val pipe = AdasPipeline(
            yolo = null,
            ufldRuntime = null,
            clrnetRuntime = null,
            sizePrior = prior,
            safeGap = rule,
            bumperOffsetM = 1.6,
            fyOverride = null,
            yHorizonFrac = 0.45f,
            adverse = false,
        )

        val speeds = listOf(16.0, 18.0, 19.5)
        for ((i, speed) in speeds.withIndex()) {
            val header = JSONObject()
                .put("type", "sensor")
                .put(
                    "gps",
                    JSONArray().put(
                        JSONObject()
                            .put("t_ns", (i + 1) * 1_000_000_000L)
                            .put("speed_mps", speed)
                            .put("speed_acc_mps", 0.15),
                    ),
                )
            val encoded = ProtocolEncoder.encode(header)
            val dec = ProtocolDecoder()
            dec.feed(encoded)
            val msg = dec.tryRead()!!
            assertEquals("sensor", msg.first.getString("type"))
            PcStreamDrain.applySensor(
                msg.first,
                onGps = { s, acc, tNs ->
                    pipe.onGps(s, acc, tNs, source = "GPS(PC)")
                },
                onImu = { _, _, _, _, _ -> },
            )
        }

        val fused = pipe.fusedSpeedMps()
        assertNotNull(fused)
        assertEquals(19.5, fused!!, 1.5)
        assertEquals("GPS(PC)", pipe.fusedSpeedSource())
        assertTrue(fused > 15.0)
    }


    @Test
    fun gpsPcKalmanUsesOnlyPipelineImuNotSimBypass() {
        val prior = RangeSizePrior.fromJson(load("size_prior_v1.json"))
        val rule = SafeGapRule.fromJson(load("safe_gap_rule_v2.json"))
        val pipe = AdasPipeline(
            yolo = null,
            ufldRuntime = null,
            clrnetRuntime = null,
            sizePrior = prior,
            safeGap = rule,
            bumperOffsetM = 1.6,
            fyOverride = null,
            yHorizonFrac = 0.45f,
            adverse = false,
        )
        pipe.onGps(18.0, 0.1, 1_000_000_000L, source = "GPS(PC)")
        // PC-stream IMU path (same onAccel entry as phone, but only PC should call it).
        pipe.onAccel(0.1f, 0.0f, 9.8f, 1_050_000_000L)
        assertEquals("GPS(PC)", pipe.fusedSpeedSource())
        assertNotNull(pipe.fusedSpeedMps())
    }

    private fun load(path: String): String {
        val stream = javaClass.classLoader!!.getResourceAsStream(path)
            ?: error("missing classpath resource $path")
        return stream.bufferedReader(StandardCharsets.UTF_8).readText()
    }
}
