/******************************************************************************
 * @brief Bound head-based exchange by unsaturated-flow limits.
 *
 * exchange_mm is the amount from calc_groundwater_exchange_head (mm per
 * runoff substep, positive downward). Two limits from the bottom-layer soil
 * apply. Both use VIC's Brooks-Corey conductivity,
 *
 *     K = Ksat Se^expt,  Se = (liquid - resid) / (max_moist - resid),
 *
 * which in terms of pressure head is K = Ksat (psi_b / psi)^n with
 * n = 2 expt / (expt - 3) and psi_b the bubbling pressure.
 *
 * Upward: a water table D metres below the hydraulic reference cannot
 * supply more than the steady capillary rise to a dry soil (Gardner, 1958):
 *
 *     q_up_max = A_n Ksat (psi_b / D)^n,  A_n = ((pi / n) / sin(pi / n))^n
 *
 * No upward bound applies when the water table is at or above the
 * reference; the saturated-soil rule handles a full column.
 *
 * Downward: the bottom layer cannot drain faster than under a unit
 * hydraulic gradient, Ksat Se^expt.
 *
 * Returns the bounded amount (mm per runoff substep, positive downward).
 *****************************************************************************/
double
bound_groundwater_exchange_head(const soil_con_struct *soil_con,
                                size_t                 lindex,
                                double                 liquid_moist_mm,
                                double                 hydraulic_reference_depth_m,
                                double                 groundwater_head_m,
                                size_t                 runoff_steps_per_day,
                                double                 exchange_mm)
{
    const double eps = 1.e-12;
    double       ksat_mm_day;
    double       expt;
    double       n;
    double       a_n;
    double       depth_below_reference_m;
    double       effective_saturation;
    double       limit_mm;

    if (soil_con == NULL || lindex >= MAX_LAYERS ||
        runoff_steps_per_day == 0 || !isfinite(exchange_mm) ||
        !isfinite(liquid_moist_mm) ||
        !isfinite(hydraulic_reference_depth_m) ||
        !isfinite(groundwater_head_m) ||
        !isfinite(soil_con->Ksat[lindex]) || soil_con->Ksat[lindex] < 0.0 ||
        !(soil_con->expt[lindex] > 3.0) ||
        !(soil_con->bubble[lindex] > 0.0) ||
        !(soil_con->max_moist[lindex] > soil_con->resid_moist[lindex])) {
        log_err("Invalid exchange-bound inputs at layer %zu.", lindex);
    }

    ksat_mm_day = soil_con->Ksat[lindex];
    expt = soil_con->expt[lindex];

    if (exchange_mm > 0.0) {
        effective_saturation =
            (liquid_moist_mm - soil_con->resid_moist[lindex]) /
            (soil_con->max_moist[lindex] - soil_con->resid_moist[lindex]);
        effective_saturation = fmax(0.0, fmin(1.0, effective_saturation));
        limit_mm = ksat_mm_day * pow(effective_saturation, expt) /
                   (double) runoff_steps_per_day;
        return fmin(exchange_mm, limit_mm);
    }

    if (exchange_mm < 0.0) {
        depth_below_reference_m =
            -groundwater_head_m - hydraulic_reference_depth_m;
        if (depth_below_reference_m <= eps) {
            return exchange_mm;
        }
        n = 2.0 * expt / (expt - 3.0);
        a_n = pow((CONST_PI / n) / sin(CONST_PI / n), n);
        limit_mm = a_n * ksat_mm_day *
                   pow(0.01 * soil_con->bubble[lindex] /
                       depth_below_reference_m, n) /
                   (double) runoff_steps_per_day;
        return fmax(exchange_mm, -limit_mm);
    }

    return exchange_mm;
}

