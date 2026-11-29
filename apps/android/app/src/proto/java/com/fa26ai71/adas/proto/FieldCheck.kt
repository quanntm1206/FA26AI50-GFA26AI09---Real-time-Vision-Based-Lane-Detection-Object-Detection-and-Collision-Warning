package com.fa26ai71.adas.proto

import java.util.Locale

/** Field drive helpers: the checklist shown before the live camera and the status line during it. Pure Kotlin, unit tested. */
object FieldCheck {
    const val MIN_BATTERY_PCT = 50
    /** Free space kept by the recorder (ProtoActivity.VIDEO_KEEP_FREE_BYTES) and the measured upper rate of the 720p video. */
    const val KEEP_FREE_BYTES = 500_000_000L
    const val VIDEO_BYTES_PER_HOUR = 2.2e9
    const val MIN_VIDEO_HOURS = 1.0
    const val MIN_MEDIA_VOLUME_SHARE = 0.6
    const val HOT_C = 40f
    const val GPS_STALE_S = 5.0

    data class Input(
        val batteryPct: Int,
        val charging: Boolean,
        val batteryTempC: Float,
        val freeBytes: Long,
        val mediaVolume: Int,
        val mediaVolumeMax: Int,
        val ringerNormal: Boolean,
        val doNotDisturb: Boolean,
        val gpsEnabled: Boolean,
        val recordVideo: Boolean,
        val rightPathOn: Boolean,
        val calibrated: Boolean,
        val fy: Double?,
        val bumperM: Double,
        val cameraHeightM: Double,
        val simSpeed: Boolean = false,
        /** Focal length at 1280 x 720 from the phone's camera data; null = the phone gives none. */
        val autoFy: Double? = null,
    )

    data class Line(val ok: Boolean, val text: String)

    fun videoHours(freeBytes: Long): Double = (freeBytes - KEEP_FREE_BYTES).coerceAtLeast(0L) / VIDEO_BYTES_PER_HOUR

    fun mediaVolumeTarget(max: Int): Int = Math.ceil(max * 0.8).toInt()

    fun lines(i: Input): List<Line> {
        fun f(v: Double, d: Int = 1) = String.format(Locale.US, "%.${d}f", v)
        val out = ArrayList<Line>()
        out += Line(i.batteryPct >= MIN_BATTERY_PCT || i.charging, "Pin ${i.batteryPct}%" + if (i.charging) " (đang sạc)" else " (chưa cắm sạc)")
        out += Line(i.batteryTempC < HOT_C, "Nhiệt độ pin ${f(i.batteryTempC.toDouble())} °C")
        if (i.recordVideo) {
            val h = videoHours(i.freeBytes)
            out += Line(h >= MIN_VIDEO_HOURS, "Bộ nhớ đủ quay khoảng ${f(h)} giờ")
        } else {
            out += Line(false, "Đang TẮT quay video (Settings)")
        }
        out += Line(
            i.mediaVolume >= i.mediaVolumeMax * MIN_MEDIA_VOLUME_SHARE,
            "Âm lượng media ${i.mediaVolume}/${i.mediaVolumeMax}",
        )
        out += Line(i.ringerNormal, if (i.ringerNormal) "Chế độ đổ chuông" else "Máy đang rung / im lặng")
        out += Line(i.doNotDisturb, if (i.doNotDisturb) "Đã bật Không làm phiền" else "Chưa bật Không làm phiền (cuộc gọi làm video ngắt)")
        out += Line(i.gpsEnabled, if (i.gpsEnabled) "GPS đang bật" else "GPS đang TẮT: không có tốc độ")
        if (i.simSpeed) out += Line(false, "Đang bật TỐC ĐỘ GIẢ (SIM): tắt trước khi chạy đường")
        if (i.rightPathOn) {
            out += Line(i.calibrated, if (i.calibrated) "Đã Setup lane ảo" else "Chưa Setup lane ảo: không có cảnh báo bên phải")
        }
        out += Line(
            true,
            "Đầu xe ${f(i.bumperM, 2)} m · cao ${f(i.cameraHeightM, 2)} m",
        )
        out += when {
            i.fy != null -> Line(true, "Tiêu cự nhập tay ${f(i.fy, 0)}")
            i.autoFy != null -> Line(true, "Tiêu cự theo thông số máy ${f(i.autoFy, 0)}")
            else -> Line(false, "Máy không báo thông số camera: dùng số của A73, khoảng cách có thể sai")
        }
        return out
    }

    /** [recSeconds] null = not recording; [gpsAgeS] null = no fix yet. */
    fun status(recSeconds: Long?, gpsAgeS: Double?, freeBytes: Long, batteryTempC: Float, sim: Boolean = false): String {
        val rec = if (recSeconds == null) "KHÔNG QUAY" else String.format(Locale.US, "REC %02d:%02d", recSeconds / 60, recSeconds % 60)
        val gps = if (gpsAgeS != null && gpsAgeS <= GPS_STALE_S) "GPS ok" else "GPS MẤT"
        val hot = if (batteryTempC >= HOT_C) " NÓNG" else ""
        val fake = if (sim) "TỐC ĐỘ GIẢ | " else ""
        return String.format(Locale.US, "%s%s | %s | %.1f GB | %.0f°C%s", fake, rec, gps, freeBytes / 1e9, batteryTempC, hot)
    }

    /** The status needs attention (drawn red): not recording although asked to, no GPS, hot or nearly full. */
    fun statusAlert(wantsVideo: Boolean, recSeconds: Long?, gpsAgeS: Double?, freeBytes: Long, batteryTempC: Float): Boolean =
        (wantsVideo && recSeconds == null) || gpsAgeS == null || gpsAgeS > GPS_STALE_S || batteryTempC >= HOT_C || freeBytes < 1_000_000_000L

    /** video.mp4, video_02.mp4, ... of one run folder. */
    fun videoFileName(segment: Int): String = if (segment <= 1) "video.mp4" else String.format(Locale.US, "video_%02d.mp4", segment)
}
