package com.fa26ai71.adas.proto

data class GpsSpeedSample(
    val videoMs: Double,
    val speedMps: Double,
    val speedAccMps: Double?,
)

class GpsCsvSpeed(private val samples: List<GpsSpeedSample>) {
    companion object {
        fun parse(text: String): GpsCsvSpeed {
            val lines = text.lineSequence().filter { it.isNotBlank() }.toList()
            if (lines.isEmpty()) return GpsCsvSpeed(emptyList())
            val header = lines.first().split(",").map { it.trim() }
            val idx = header.withIndex().associate { it.value to it.index }
            fun col(name: String): Int = idx[name] ?: -1
            val iVideo = col("video_ms")
            val iSpeed = col("speed_mps")
            val iAcc = col("speed_acc_mps")
            val out = ArrayList<GpsSpeedSample>()
            for (line in lines.drop(1)) {
                val p = line.split(",")
                if (iVideo < 0 || iSpeed < 0 || iVideo >= p.size || iSpeed >= p.size) continue
                val video = p[iVideo].toDoubleOrNull() ?: continue
                val speed = p[iSpeed].toDoubleOrNull() ?: continue
                val acc = if (iAcc >= 0 && iAcc < p.size) p[iAcc].toDoubleOrNull() else null
                out += GpsSpeedSample(video, speed, acc)
            }
            out.sortBy { it.videoMs }
            return GpsCsvSpeed(out)
        }
    }

    val size: Int get() = samples.size

    fun samples(): List<GpsSpeedSample> = samples

    fun at(videoMs: Double, maxGapMs: Double = 1500.0): GpsSpeedSample? {
        if (samples.isEmpty()) return null
        // nearest within gap
        val best = samples.minByOrNull { kotlin.math.abs(it.videoMs - videoMs) } ?: return null
        if (kotlin.math.abs(best.videoMs - videoMs) > maxGapMs) return null
        return best
    }
}
