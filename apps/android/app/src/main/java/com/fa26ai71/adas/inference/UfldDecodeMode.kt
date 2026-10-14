package com.fa26ai71.adas.inference

/**
 * UFLD row decode options (ufld_decode_protocol_v1 candidates).
 * Default [FULL] is today's full softmax expectation.
 */
sealed class UfldDecodeMode {
    /** D0: full softmax expectation over 200 cells. */
    data object Full : UfldDecodeMode()

    /** D1: local expectation over argmax ± 1 cell. */
    data object Local1 : UfldDecodeMode()

    /**
     * D2: full expectation, drop the row point when second-peak ratio
     * (max prob outside argmax±3 / max prob) > [tau].
     */
    data class Gate(val tau: Double) : UfldDecodeMode()

    companion object {
        fun fromWire(raw: String?): UfldDecodeMode {
            val s = raw?.trim()?.lowercase().orEmpty()
            if (s.isEmpty() || s == "full") return Full
            if (s == "local1") return Local1
            if (s.startsWith("gate:")) {
                val tau = s.removePrefix("gate:").toDoubleOrNull()
                    ?: throw IllegalArgumentException("bad ufld_decode gate tau: $raw")
                return Gate(tau)
            }
            throw IllegalArgumentException("unknown ufld_decode: $raw")
        }

        fun toWire(mode: UfldDecodeMode): String = when (mode) {
            Full -> "full"
            Local1 -> "local1"
            is Gate -> "gate:${mode.tau}"
        }
    }
}
