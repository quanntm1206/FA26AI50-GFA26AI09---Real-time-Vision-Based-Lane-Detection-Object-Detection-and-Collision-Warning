package com.fa26ai71.adas.contracts

import java.io.File
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class ContractV2Test {
    private val json = Json {
        ignoreUnknownKeys = false
        explicitNulls = true
    }

    @Test
    fun `golden frame round trips without changing v2 semantics`() {
        val source = File("src/test/resources/frame_record_v2.json").readText()
        val record = json.decodeFromString<FrameRecordV2>(source)

        assertEquals("2.0", record.contractVersion)
        assertEquals(1_250_000_000L, record.timestampNs)
        assertEquals("track-7", record.geometricRanges.single().trackId)
        assertEquals("SAME_LANE", record.trackLaneRelations.single().relation)
        assertEquals(-0.28, record.lanePosition?.correctionToCenterM ?: 0.0, 1e-9)

        val restored = json.decodeFromString<FrameRecordV2>(json.encodeToString(record))
        assertEquals(record, restored)
    }

    @Test
    fun `unknown values remain null instead of sentinel numbers`() {
        val estimate = GeometricRangeEstimate(
            trackId = "track-8",
            confidence = 0.0,
            stale = true,
            reasonCodes = listOf("NO_VALID_RANGE_CUE"),
            timestampNs = 2_000_000_000L,
        )

        assertNull(estimate.rangeLongitudinalM)
        assertNull(estimate.rangeSigmaM)
    }

    @Test
    fun `unsupported contract version fails closed`() {
        val invalid = File("src/test/resources/frame_record_v2.json")
            .readText()
            .replace("\"2.0\"", "\"1.0\"")

        assertThrows(IllegalArgumentException::class.java) {
            FrameRecordV2.decodeStrict(invalid, json)
        }
    }

    @Test
    fun `track lane relation rejects reversed intervals`() {
        assertThrows(IllegalArgumentException::class.java) {
            TrackLaneRelation(
                trackId = "track-7",
                relation = "SAME_LANE",
                laneIntervalM = listOf(1.0, -1.0),
                predictionHorizonS = 2.0,
                timestampNs = 1L,
            )
        }
    }
}
