package com.fa26ai71.adas.proto

import android.content.res.AssetManager
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/** One GPS fix for map matching; [bearingDeg] / [speedMps] null or NaN = unknown. */
data class RoadFix(val videoMs: Double, val lat: Double, val lon: Double, val bearingDeg: Double?, val speedMps: Double?)

/** Result of [OsmRoadIndex.match]: [wayId] -1 = no way (then [divided] false, distances NaN). */
data class RoadMatch(val wayId: Long, val divided: Boolean, val distM: Double, val headingDiffDeg: Double) {
    companion object { val NONE = RoadMatch(-1L, false, Double.NaN, Double.NaN) }
}

/**
 * amendment 59 (S12): offline OSM road table of the app and the map matcher. Mirror of `WayIndex` / `match_fixes` in scripts/phone/osm_divided.py:
 * nearest way segment within [MATCH_DIST_M] whose direction differs from the GPS bearing by less than [MATCH_HEADING_DEG] (oneway segments by
 * direction, two-way segments in either direction); with a missing bearing / speed or a speed below [MIN_SPEED_MPS] the previous match is kept.
 * divided = the matched way is oneway (yes / -1) or dual_carriageway AND another oneway way has a segment within [PARALLEL_DIST_M] of the fix
 * whose direction differs by more than [OPPOSITE_DEG] from the matched direction.
 *
 * Asset (scripts/phone/osm_road_asset.py, `osm_divided_hcm.bin` + `.json` header with the ENU origin): local ENU metres, float32.
 * [match] keeps the previous match, so one instance follows one drive; [reset] starts a new one. Pure Kotlin except [fromAssets].
 */
class OsmRoadIndex(ways: List<Way>, val lat0: Double, val lon0: Double) {
    /** [flags]: bit0 oneway=yes, bit1 oneway=-1, bit2 dual_carriageway, bit3 divided_way (informational); [xy] = x0, y0, x1, y1, ... (ENU m). */
    class Way(val id: Long, val flags: Int, val xy: FloatArray) {
        val oneway: Boolean get() = flags and (F_ONEWAY or F_REVERSE) != 0
        val dual: Boolean get() = flags and F_DUAL != 0
    }

    private val wayIds: LongArray = LongArray(ways.size) { ways[it].id }
    private val wayCapable = BooleanArray(ways.size) { ways[it].oneway || ways[it].dual }   // oneway or dual: can be divided
    private val x1: DoubleArray
    private val y1: DoubleArray
    private val x2: DoubleArray
    private val y2: DoubleArray
    private val segWay: IntArray
    private val segOneway: BooleanArray
    private val segBearing: DoubleArray
    val segmentCount: Int get() = segWay.size
    val wayCount: Int get() = wayIds.size

    private val cell: Double
    private val minX: Double
    private val minY: Double
    private val nx: Int
    private val ny: Int
    private val cellStart: IntArray
    private val cellSeg: IntArray
    private val stamp: IntArray
    private var stampNo = 0
    private var prev: RoadMatch? = null

    init {
        var n = 0
        for (w in ways) n += max(w.xy.size / 2 - 1, 0)
        val ax = DoubleArray(n); val ay = DoubleArray(n); val bx = DoubleArray(n); val by = DoubleArray(n)
        val sw = IntArray(n); val so = BooleanArray(n); val sb = DoubleArray(n)
        var k = 0
        for ((wi, w) in ways.withIndex()) {
            val sgn = if (w.flags and F_ONEWAY != 0) 1 else if (w.flags and F_REVERSE != 0) -1 else 0
            for (a in 0 until w.xy.size / 2 - 1) {
                val xa = w.xy[2 * a].toDouble(); val ya = w.xy[2 * a + 1].toDouble()
                val xb = w.xy[2 * a + 2].toDouble(); val yb = w.xy[2 * a + 3].toDouble()
                if (xa == xb && ya == yb) continue
                ax[k] = xa; ay[k] = ya; bx[k] = xb; by[k] = yb
                sw[k] = wi; so[k] = sgn != 0
                val b = norm360(Math.toDegrees(atan2(xb - xa, yb - ya)))
                sb[k] = if (sgn < 0) norm360(b + 180.0) else b
                k++
            }
        }
        x1 = ax.copyOf(k); y1 = ay.copyOf(k); x2 = bx.copyOf(k); y2 = by.copyOf(k)
        segWay = sw.copyOf(k); segOneway = so.copyOf(k); segBearing = sb.copyOf(k)
        stamp = IntArray(k)
        var loX = Double.MAX_VALUE; var loY = Double.MAX_VALUE; var hiX = -Double.MAX_VALUE; var hiY = -Double.MAX_VALUE
        for (i in 0 until k) {
            loX = min(loX, min(x1[i], x2[i])); hiX = max(hiX, max(x1[i], x2[i]))
            loY = min(loY, min(y1[i], y2[i])); hiY = max(hiY, max(y1[i], y2[i]))
        }
        if (k == 0) { loX = 0.0; loY = 0.0; hiX = 1.0; hiY = 1.0 }
        var c = CELL_M
        while (((hiX - loX) / c + 1) * ((hiY - loY) / c + 1) > MAX_CELLS) c *= 2.0
        cell = c; minX = loX; minY = loY
        nx = ((hiX - loX) / c).toInt() + 1; ny = ((hiY - loY) / c).toInt() + 1
        val start = IntArray(nx * ny + 1)
        for (i in 0 until k) {
            for (cy in cellY(min(y1[i], y2[i]))..cellY(max(y1[i], y2[i]))) for (cx in cellX(min(x1[i], x2[i]))..cellX(max(x1[i], x2[i]))) start[cy * nx + cx + 1]++
        }
        for (i in 0 until nx * ny) start[i + 1] += start[i]
        val seg = IntArray(start[nx * ny])
        val fill = start.copyOf()
        for (i in 0 until k) {
            for (cy in cellY(min(y1[i], y2[i]))..cellY(max(y1[i], y2[i]))) for (cx in cellX(min(x1[i], x2[i]))..cellX(max(x1[i], x2[i]))) seg[fill[cy * nx + cx]++] = i
        }
        cellStart = start
        cellSeg = seg
    }

    private fun cellX(x: Double): Int = min(max(floor((x - minX) / cell).toInt(), 0), nx - 1)
    private fun cellY(y: Double): Int = min(max(floor((y - minY) / cell).toInt(), 0), ny - 1)

    fun toEast(lon: Double): Double = (lon - lon0) * M_PER_DEG * cos(lat0 * PI / 180.0)
    fun toNorth(lat: Double): Double = (lat - lat0) * M_PER_DEG

    /** Forget the previous match (new drive / replay restart). */
    @Synchronized fun reset() { prev = null }

    /** Segments within [reach] of (px, py): the indices into [out] (ascending) and their perpendicular distances; returns the count. */
    private fun near(px: Double, py: Double, reach: Double, out: IntArray, dist: DoubleArray): Int {
        if (segWay.isEmpty()) return 0
        if (px + reach < minX || py + reach < minY) return 0
        if (px - reach > minX + nx * cell || py - reach > minY + ny * cell) return 0
        if (++stampNo == Int.MAX_VALUE) { stamp.fill(0); stampNo = 1 }
        var cnt = 0
        for (cy in cellY(py - reach)..cellY(py + reach)) for (cx in cellX(px - reach)..cellX(px + reach)) {
            val c = cy * nx + cx
            for (p in cellStart[c] until cellStart[c + 1]) {
                val i = cellSeg[p]
                if (stamp[i] == stampNo) continue
                stamp[i] = stampNo
                if (min(x1[i], x2[i]) - reach > px || max(x1[i], x2[i]) + reach < px ||
                    min(y1[i], y2[i]) - reach > py || max(y1[i], y2[i]) + reach < py) continue
                val dx = x2[i] - x1[i]; val dy = y2[i] - y1[i]
                val t = min(max(((px - x1[i]) * dx + (py - y1[i]) * dy) / (dx * dx + dy * dy), 0.0), 1.0)
                val d = hypot(px - (x1[i] + t * dx), py - (y1[i] + t * dy))
                if (d > reach) continue
                if (cnt == out.size) return cnt      // buffers are sized for any realistic query (see [BUF]); never reached on a road network
                out[cnt] = i; dist[cnt] = d; cnt++
            }
        }
        return cnt
    }

    private val bufIdx = IntArray(BUF)
    private val bufDist = DoubleArray(BUF)

    private fun headingDiff(i: Int, bearing: Double): Double {
        val d = angDiff(segBearing[i], bearing)
        return if (segOneway[i]) d else min(d, 180.0 - d)
    }

    private fun dividedAt(px: Double, py: Double, j: Int, bearing: Double?): Boolean {
        val w = segWay[j]
        if (!wayCapable[w]) return false
        var dm = segBearing[j]
        if (!segOneway[j] && bearing != null && angDiff(dm, bearing) > 90.0) dm = (dm + 180.0) % 360.0
        val n = near(px, py, PARALLEL_DIST_M, bufIdx, bufDist)
        for (q in 0 until n) {
            val i = bufIdx[q]
            if (segWay[i] != w && segOneway[i] && angDiff(segBearing[i], dm) > OPPOSITE_DEG) return true
        }
        return false
    }

    /**
     * Match one fix. [bearingDeg] / [speedMps] null or NaN, or a speed below [MIN_SPEED_MPS], keep the previous match (none yet: [RoadMatch.NONE]);
     * a fix without a way within the rules gives [RoadMatch.NONE] and forgets the previous match.
     */
    @Synchronized fun match(lat: Double, lon: Double, bearingDeg: Double?, speedMps: Double?): RoadMatch {
        val keep = bearingDeg == null || bearingDeg.isNaN() || speedMps == null || speedMps.isNaN() || speedMps < MIN_SPEED_MPS
        if (keep) return prev ?: RoadMatch.NONE
        val px = toEast(lon); val py = toNorth(lat)
        val n = near(px, py, MATCH_DIST_M, bufIdx, bufDist)
        var best = -1
        var bestD = Double.MAX_VALUE; var bestHd = Double.NaN
        for (q in 0 until n) {
            val i = bufIdx[q]
            val hd = headingDiff(i, bearingDeg!!)
            if (hd >= MATCH_HEADING_DEG) continue
            val d = bufDist[q]
            if (d < bestD || (d == bestD && i < best)) { best = i; bestD = d; bestHd = hd }
        }
        if (best < 0) { prev = null; return RoadMatch.NONE }
        val r = RoadMatch(wayIds[segWay[best]], dividedAt(px, py, best, bearingDeg), bestD, bestHd)
        prev = r
        return r
    }

    companion object {
        const val F_ONEWAY = 1
        const val F_REVERSE = 2
        const val F_DUAL = 4
        const val F_DIVIDED = 8
        const val ASSET_BIN = "osm_divided_hcm.bin"
        const val ASSET_HEADER = "osm_divided_hcm.json"
        const val MATCH_DIST_M = 15.0
        const val MATCH_HEADING_DEG = 30.0
        const val MIN_SPEED_MPS = 2.0
        const val PARALLEL_DIST_M = 40.0
        const val OPPOSITE_DEG = 150.0
        const val M_PER_DEG = 111_320.0
        private const val CELL_M = 64.0
        private const val MAX_CELLS = 4_000_000.0
        private const val BUF = 4096

        private fun norm360(a: Double): Double = ((a % 360.0) + 360.0) % 360.0

        /** Smallest absolute difference of two bearings, [0, 180] (`ang_diff` of osm_divided.py). */
        fun angDiff(a: Double, b: Double): Double = abs(((a - b + 180.0) % 360.0 + 360.0) % 360.0 - 180.0)

        /** Parse the binary asset (see scripts/phone/osm_road_asset.py); [header] = the json next to it (origin, ways, bytes, sha256). */
        fun load(bin: ByteArray, header: String): OsmRoadIndex {
            val h = JSONObject(header)
            require(bin.size == h.getInt("bytes")) { "road asset ${bin.size} bytes != header ${h.getInt("bytes")}" }
            val sha = MessageDigest.getInstance("SHA-256").digest(bin).joinToString("") { "%02x".format(it) }
            require(sha == h.getString("sha256")) { "road asset sha256 $sha != header" }
            val b = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN)
            require(b.get().toInt().toChar() == 'O' && b.get().toInt().toChar() == 'S' && b.get().toInt().toChar() == 'M' &&
                b.get().toInt().toChar() == 'D') { "not an OSMD road asset" }
            require(b.int == 1) { "road asset version" }
            val nw = b.int; val nn = b.int
            require(nw == h.getInt("ways") && nn == h.getInt("nodes")) { "road asset counts differ from the header" }
            val ids = LongArray(nw); val fl = IntArray(nw); val cnt = IntArray(nw)
            for (i in 0 until nw) { ids[i] = b.long; fl[i] = b.get().toInt() and 0xFF; cnt[i] = b.int }
            val ways = ArrayList<Way>(nw)
            for (i in 0 until nw) {
                val xy = FloatArray(cnt[i] * 2)
                for (q in xy.indices) xy[q] = b.float
                ways.add(Way(ids[i], fl[i], xy))
            }
            return OsmRoadIndex(ways, h.getDouble("origin_lat"), h.getDouble("origin_lon"))
        }

        /** The index of the app assets ([ASSET_BIN] + [ASSET_HEADER]); null when the road table is not packaged (it is generated, see the .gitignore). */
        fun fromAssets(assets: AssetManager): OsmRoadIndex? = try {
            val bin = assets.open(ASSET_BIN).use { it.readBytes() }
            load(bin, assets.open(ASSET_HEADER).bufferedReader().use { it.readText() })
        } catch (_: java.io.FileNotFoundException) {
            null
        }

        /**
         * Matches of all [fixes] in order (a fresh [OsmRoadIndex.match] state): the replay road timeline. Rows without a position
         * (NaN, or lat = lon = 0) are skipped as `read_gps` does.
         */
        fun matchAll(index: OsmRoadIndex, fixes: List<RoadFix>): RoadTimeline {
            index.reset()
            val ok = fixes.filter { !it.lat.isNaN() && !it.lon.isNaN() && !it.videoMs.isNaN() && (it.lat != 0.0 || it.lon != 0.0) }.sortedBy { it.videoMs }
            return RoadTimeline(DoubleArray(ok.size) { ok[it].videoMs }, ok.map { index.match(it.lat, it.lon, it.bearingDeg, it.speedMps) })
        }
    }
}

/** Matches per GPS fix in video time. [at] = the match of the fix nearest to a video time (any gap, as `road_rows` of osm_divided.py). */
class RoadTimeline(private val videoMs: DoubleArray, private val matches: List<RoadMatch>) {
    val size: Int get() = videoMs.size

    fun at(ms: Double): RoadMatch? {
        if (videoMs.isEmpty()) return null
        var lo = 0; var hi = videoMs.size
        while (lo < hi) { val mid = (lo + hi) ushr 1; if (videoMs[mid] < ms) lo = mid + 1 else hi = mid }
        val a = max(lo - 1, 0); val b = min(lo, videoMs.size - 1)
        return matches[if (abs(videoMs[a] - ms) <= abs(videoMs[b] - ms)) a else b]
    }
}
