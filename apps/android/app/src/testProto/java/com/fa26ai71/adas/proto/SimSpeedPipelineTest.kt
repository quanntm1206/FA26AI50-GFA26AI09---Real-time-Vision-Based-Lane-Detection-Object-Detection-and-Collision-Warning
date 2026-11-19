package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets
import kotlin.math.abs

class SimSpeedPipelineTest {
    private fun pipe(): AdasPipeline {
        val prior = RangeSizePrior.fromJson(load("size_prior_v1.json"))
        val rule = SafeGapRule.fromJson(load("safe_gap_rule_v2.json"))
        return AdasPipeline(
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
    }

    @Test
    fun sim58KmhIgnoresNoisyPhoneAccelRequiredGap3222m() {
        val rule = SafeGapRule.fromJson(load("safe_gap_rule_v2.json"))
        val p = pipe()
        val t0 = 1_000_000_000L
        p.setSimSpeed(58.0, t0)
        // Noisy phone accelerometer while device is static on a stand.
        for (i in 1..80) {
            val t = t0 + i * 20_000_000L
            val ax = 0.4f + (i % 5) * 0.15f
            val ay = -0.3f + (i % 7) * 0.1f
            val az = 9.6f + (i % 3) * 0.2f
            p.onAccel(ax, ay, az, t)
        }
        val speed = p.fusedSpeedMps()
        assertNotNull(speed)
        assertEquals(58.0 / 3.6, speed!!, 1e-9)
        assertEquals(0.0, p.fusedSpeedSigmaMps()!!, 1e-12)
        assertEquals("SIM", p.fusedSpeedSource())

        val (gap, ruleId, _) = rule.requiredGapM(speed)
        assertNotNull(gap)
        // v2 below 60 km/h: 2 s headway → 58/3.6 * 2 = 32.222… m (not the 55 m table row).
        assertEquals(58.0 / 3.6 * 2.0, gap!!, 1e-6)
        assertEquals("time_headway_2s", ruleId)

        val assess = rule.assess(
            rangeM = 40.0,
            rangeSigmaM = 1.0,
            speedMps = speed,
            speedSigmaMps = p.fusedSpeedSigmaMps(),
            adverse = false,
            k = 0.0,
        )
        assertEquals(32.22222222222222, assess.requiredGapM!!, 1e-4)
        assertTrue(abs(assess.requiredGapM!! - 55.0) > 1.0)
    }

    @Test
    fun gpsClearsSimAndUsesKalman() {
        val p = pipe()
        p.setSimSpeed(58.0, 1_000_000_000L)
        assertEquals("SIM", p.fusedSpeedSource())
        p.onGps(16.0, 0.1, 2_000_000_000L, source = "GPS")
        assertEquals("GPS", p.fusedSpeedSource())
        assertEquals(16.0, p.fusedSpeedMps()!!, 0.5)
    }

    private fun load(path: String): String {
        val stream = javaClass.classLoader!!.getResourceAsStream(path)
            ?: error("missing classpath resource $path")
        return stream.bufferedReader(StandardCharsets.UTF_8).readText()
    }
}
