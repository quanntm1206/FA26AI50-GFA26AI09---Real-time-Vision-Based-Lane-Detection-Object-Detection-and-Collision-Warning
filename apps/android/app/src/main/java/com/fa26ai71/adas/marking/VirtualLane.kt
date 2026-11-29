package com.fa26ai71.adas.marking

import kotlin.math.floor
import kotlin.math.max

/**
 * Virtual ego lane (app_fps_protocol_v1 amendment 6, candidate VL): two straight lines from the bottom edge of the image to the
 * vanishing point (x0, y0). Lane boundaries of a flat road converge to the vanishing point (Lee et al., VPGNet, ICCV 2017,
 * doi:10.1109/ICCV.2017.215), so a boundary is fixed by its x at the bottom row y = H and the point (x0, y0):
 * x(y) = x0 + (xBottom - x0) * (y - y0) / (H - y0). The width therefore grows linearly from 0 at the horizon row to
 * xR - xL at the bottom: [widthAt]. [lines] samples both boundaries every `stepPx` from y = H up to y0 + [END_FRAC] * H (8 % of the
 * image height below the horizon, where a flat-road lane is still wider than a pixel or two).
 *
 * Two factories. [fromGeometry]: the bottom points of a corridor of [DEFAULT_CAR_WIDTH_M] (the ego car) centred on the principal
 * point, from the flat-road geometry of Stein, Mano, Shashua (IEEE IV 2003, doi:10.1109/IVS.2003.1212895) with the camera height.
 * [fromCalibration]: the bottom points are given (a calibrated lane width).
 *
 * Camera geometry is the one the proto app already uses: GeoCorridor (LeadSelector.kt, RunConfig lead=geo) maps the box bottom
 * (u, y) to the lateral offset X = (u - cx) * camH / (y - horizonY) (f_x ~ f_y), so a corridor of half width X has its boundary
 * at u = cx + X * (y - horizonY) / camH. That is [fromGeometry] evaluated at y = H, with the VP row as horizonY. Check of the sign
 * convention (the CARLA corridor once failed with WIDTH_OUT_OF_RANGE from a pitch sign error): a horizon row above the bottom edge
 * (y0 < H) gives a positive width that is largest at the bottom and shrinks to 0 at the horizon; raising the horizon (smaller y0)
 * widens the corridor at the bottom. VirtualLaneTest checks both.
 */
class VirtualLane(
    /** Vanishing point (pixels). */
    val x0: Float,
    val y0: Float,
    /** x of the left / right boundary at the bottom row y = [imageH]. */
    val xL: Float,
    val xR: Float,
    val imageW: Int,
    val imageH: Int,
) {
    init {
        require(imageW > 0 && imageH > 0) { "image ${imageW}x$imageH" }
        require(y0 < imageH) { "vanishing row $y0 is not above the bottom row $imageH" }
    }

    /** H - y0 > 0 */
    private val below: Double get() = imageH.toDouble() - y0.toDouble()

    private fun boundaryX(xBottom: Float, y: Double): Double =
        x0.toDouble() + (xBottom.toDouble() - x0.toDouble()) * (y - y0.toDouble()) / below

    /**
     * Left and right boundary as points (x, y) every [stepPx] of y from the bottom row up to y0 + [END_FRAC] * H; that last row itself
     * is added when it is not on the grid. Empty lists when the horizon is so low that y0 + [END_FRAC] * H lies below the bottom row.
     */
    fun lines(stepPx: Float = 10f): Pair<List<Pair<Float, Float>>, List<Pair<Float, Float>>> {
        require(stepPx > 0f) { "stepPx $stepPx" }
        val h = imageH.toDouble()
        val yEnd = y0.toDouble() + END_FRAC * h
        if (yEnd > h) return emptyList<Pair<Float, Float>>() to emptyList()
        val step = stepPx.toDouble()
        val n = floor((h - yEnd) / step + GRID_EPS).toInt() + 1
        val rows = ArrayList<Double>(n + 1)
        for (k in 0 until n) rows.add(h - k * step)
        if (rows.last() - yEnd > END_EPS) rows.add(yEnd)
        val left = rows.map { y -> boundaryX(xL, y).toFloat() to y.toFloat() }
        val right = rows.map { y -> boundaryX(xR, y).toFloat() to y.toFloat() }
        return left to right
    }

    /** Distance between the boundaries (px) at row [y]: (xR - xL) * (y - y0) / (H - y0), 0 at and above the horizon row. */
    fun widthAt(y: Float): Float =
        max(0.0, (xR.toDouble() - xL.toDouble()) * (y.toDouble() - y0.toDouble()) / below).toFloat()

    companion object {
        /** The lines end at y0 + END_FRAC * H. */
        const val END_FRAC = 0.08
        const val DEFAULT_CAR_WIDTH_M = 1.8f
        /** Camera height of the A73 mount (DepthTtcStage.A73_CAM_H_M, RunConfig camH default). */
        const val DEFAULT_CAM_H_M = 1.5f
        private const val GRID_EPS = 1e-9
        private const val END_EPS = 1e-6

        /**
         * Corridor of an ego car [carWidthM] wide on a flat road, camera [camH] metres above it, horizon row = [vp].y: boundary at the
         * bottom row u = cx +- (carWidthM / 2) * (H - y0) / camH (the inverse of GeoCorridor), cx = imageW / 2, then straight to the VP.
         *
         * [fy] = focal length in pixels along y: AdasPipeline passes RangeSizePrior.fyForFrameWidth(bitmap.width, fyOverride), the
         * value of the range code path of the same frame. With [fx] = [fy] (the default; GeoCorridor assumes f_x ~ f_y) it cancels from
         * u - cx = X * (y - y0) / camH, so it only enters as the factor fx / fy; pass the real [fx] to correct for non-square pixels.
         */
        fun fromGeometry(
            vp: VpPoint,
            imageW: Int,
            imageH: Int,
            carWidthM: Float = DEFAULT_CAR_WIDTH_M,
            camH: Float = DEFAULT_CAM_H_M,
            fy: Float,
            fx: Float = fy,
        ): VirtualLane {
            require(carWidthM > 0f && camH > 0f) { "carWidthM $carWidthM, camH $camH" }
            require(fy > 0f && fx > 0f) { "fy $fy, fx $fx" }
            require(vp.y < imageH) { "vanishing row ${vp.y} is not above the bottom row $imageH" }
            val half = (carWidthM / 2.0) * (fx.toDouble() / fy.toDouble()) * (imageH.toDouble() - vp.y.toDouble()) / camH.toDouble()
            val cx = imageW / 2.0
            return VirtualLane(vp.x, vp.y, (cx - half).toFloat(), (cx + half).toFloat(), imageW, imageH)
        }

        /** Corridor with the given boundary x at the bottom row ([xL] < [xR]) and the vanishing point [vp]. */
        fun fromCalibration(vp: VpPoint, xL: Float, xR: Float, imageW: Int, imageH: Int): VirtualLane {
            require(xL < xR) { "xL $xL must be left of xR $xR" }
            return VirtualLane(vp.x, vp.y, xL, xR, imageW, imageH)
        }
    }
}
