#pragma once

#include "../internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

struct ApproximateBatchDimensions {
    int node_count = 0;
    int length = 0;
    int pair_count = 0;
};

ApproximateBatchDimensions validate_batch_coordinates_and_pairs(
    const CoordinateArray& coordinates,
    const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& left,
    const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& right
);

void validate_batch_pair_indices(
    const std::int32_t* left,
    const std::int32_t* right,
    int pair_count,
    int node_count
);

void validate_batch_match_range(
    const CoordinateArray& scales,
    int length,
    int min_matches,
    int match_limit
);

template <typename RetainedCount>
struct ApproximateBatchOutputs {
    py::array_t<Scalar> objective;
    py::array_t<Scalar> rmsd;
    py::array_t<std::uint64_t> correspondence_code;
    py::array_t<std::uint8_t> matched_length;
    py::array_t<std::uint16_t> raw_unique_count;
    py::array_t<std::uint16_t> evaluated_pose_count;
    py::array_t<RetainedCount> retained_correspondence_count;
    py::array_t<RetainedCount> converged_correspondence_count;
    py::array_t<std::uint16_t> refinement_dp_evaluations;
    py::array_t<std::uint16_t> refinement_kabsch_evaluations;
    py::array_t<std::uint16_t> refinement_dp_evaluations_by_round;
    py::array_t<std::uint16_t> refinement_kabsch_evaluations_by_round;
    py::array_t<std::uint64_t> minimum_objective_correspondence_code_by_round;
    py::array_t<std::uint8_t> reference_state_hit_by_round;
    py::array_t<double> pose_generation_seconds;
    py::array_t<double> pose_ranking_seconds;
    py::array_t<double> first_dp_seconds;
    py::array_t<double> raw_quotient_seconds;
    py::array_t<double> raw_kabsch_seconds;
    py::array_t<double> refinement_bookkeeping_seconds;
    py::array_t<double> refinement_dp_seconds;
    py::array_t<double> refinement_kabsch_seconds;
    py::array_t<double> final_selection_seconds;
    py::array_t<std::uint8_t> status;

    Scalar* objective_data;
    Scalar* rmsd_data;
    std::uint64_t* code_data;
    std::uint8_t* matched_data;
    std::uint16_t* raw_unique_data;
    std::uint16_t* pose_count_data;
    RetainedCount* retained_data;
    RetainedCount* converged_data;
    std::uint16_t* refinement_dp_data;
    std::uint16_t* refinement_kabsch_data;
    std::uint16_t* refinement_dp_round_data;
    std::uint16_t* refinement_kabsch_round_data;
    int refinement_round_count;
    std::uint64_t* minimum_objective_code_round_data;
    std::uint8_t* reference_hit_round_data;
    int audit_round_count;
    double* pose_generation_seconds_data;
    double* pose_ranking_seconds_data;
    double* first_dp_seconds_data;
    double* raw_quotient_seconds_data;
    double* raw_kabsch_seconds_data;
    double* refinement_bookkeeping_seconds_data;
    double* refinement_dp_seconds_data;
    double* refinement_kabsch_seconds_data;
    double* final_selection_seconds_data;
    std::uint8_t* status_data;
    bool diagnostics_enabled;
    bool audit_enabled;

    explicit ApproximateBatchOutputs(
        int pair_count,
        int refinement_iterations,
        bool diagnostics = true,
        bool audit = true
    )
        : objective(pair_count),
          rmsd(pair_count),
          correspondence_code(pair_count),
          matched_length(pair_count),
          raw_unique_count(pair_count),
          evaluated_pose_count(pair_count),
          retained_correspondence_count(pair_count),
          converged_correspondence_count(pair_count),
          refinement_dp_evaluations(pair_count),
          refinement_kabsch_evaluations(pair_count),
          refinement_dp_evaluations_by_round({
              static_cast<py::ssize_t>(pair_count),
              static_cast<py::ssize_t>(diagnostics ? refinement_iterations : 0),
          }),
          refinement_kabsch_evaluations_by_round({
              static_cast<py::ssize_t>(pair_count),
              static_cast<py::ssize_t>(diagnostics ? refinement_iterations : 0),
          }),
          minimum_objective_correspondence_code_by_round({
              static_cast<py::ssize_t>(pair_count),
              static_cast<py::ssize_t>(audit ? refinement_iterations + 1 : 0),
          }),
          reference_state_hit_by_round({
              static_cast<py::ssize_t>(pair_count),
              static_cast<py::ssize_t>(audit ? refinement_iterations + 1 : 0),
          }),
          pose_generation_seconds(diagnostics ? pair_count : 0),
          pose_ranking_seconds(diagnostics ? pair_count : 0),
          first_dp_seconds(diagnostics ? pair_count : 0),
          raw_quotient_seconds(diagnostics ? pair_count : 0),
          raw_kabsch_seconds(diagnostics ? pair_count : 0),
          refinement_bookkeeping_seconds(diagnostics ? pair_count : 0),
          refinement_dp_seconds(diagnostics ? pair_count : 0),
          refinement_kabsch_seconds(diagnostics ? pair_count : 0),
          final_selection_seconds(diagnostics ? pair_count : 0),
          status(pair_count),
          objective_data(objective.mutable_data()),
          rmsd_data(rmsd.mutable_data()),
          code_data(correspondence_code.mutable_data()),
          matched_data(matched_length.mutable_data()),
          raw_unique_data(raw_unique_count.mutable_data()),
          pose_count_data(evaluated_pose_count.mutable_data()),
          retained_data(retained_correspondence_count.mutable_data()),
          converged_data(converged_correspondence_count.mutable_data()),
          refinement_dp_data(refinement_dp_evaluations.mutable_data()),
          refinement_kabsch_data(
              refinement_kabsch_evaluations.mutable_data()
          ),
          refinement_dp_round_data(
              refinement_dp_evaluations_by_round.mutable_data()
          ),
          refinement_kabsch_round_data(
              refinement_kabsch_evaluations_by_round.mutable_data()
          ),
          refinement_round_count(diagnostics ? refinement_iterations : 0),
          minimum_objective_code_round_data(
              minimum_objective_correspondence_code_by_round.mutable_data()
          ),
          reference_hit_round_data(reference_state_hit_by_round.mutable_data()),
          audit_round_count(audit ? refinement_iterations + 1 : 0),
          pose_generation_seconds_data(pose_generation_seconds.mutable_data()),
          pose_ranking_seconds_data(pose_ranking_seconds.mutable_data()),
          first_dp_seconds_data(first_dp_seconds.mutable_data()),
          raw_quotient_seconds_data(raw_quotient_seconds.mutable_data()),
          raw_kabsch_seconds_data(raw_kabsch_seconds.mutable_data()),
          refinement_bookkeeping_seconds_data(
              refinement_bookkeeping_seconds.mutable_data()
          ),
          refinement_dp_seconds_data(refinement_dp_seconds.mutable_data()),
          refinement_kabsch_seconds_data(
              refinement_kabsch_seconds.mutable_data()
          ),
          final_selection_seconds_data(final_selection_seconds.mutable_data()),
          status_data(status.mutable_data()),
          diagnostics_enabled(diagnostics),
          audit_enabled(audit) {
        if (audit_enabled) {
            std::fill_n(
                minimum_objective_code_round_data,
                static_cast<std::size_t>(pair_count) * audit_round_count,
                std::uint64_t{0}
            );
            std::fill_n(
                reference_hit_round_data,
                static_cast<std::size_t>(pair_count) * audit_round_count,
                std::uint8_t{0}
            );
        }
    }

    void write(int pair, const ApproximatePairOutput& output) {
        objective_data[pair] = static_cast<Scalar>(output.objective);
        rmsd_data[pair] = static_cast<Scalar>(output.rmsd);
        code_data[pair] = output.code;
        matched_data[pair] = static_cast<std::uint8_t>(output.matched_length);
        raw_unique_data[pair] = static_cast<std::uint16_t>(output.raw_unique_count);
        pose_count_data[pair] = static_cast<std::uint16_t>(output.evaluated_pose_count);
        retained_data[pair] = static_cast<RetainedCount>(
            output.retained_correspondence_count
        );
        converged_data[pair] = static_cast<RetainedCount>(
            output.converged_correspondence_count
        );
        refinement_dp_data[pair] = static_cast<std::uint16_t>(
            output.refinement_dp_evaluations
        );
        refinement_kabsch_data[pair] = static_cast<std::uint16_t>(
            output.refinement_kabsch_evaluations
        );
        if (diagnostics_enabled) {
            pose_generation_seconds_data[pair] = output.pose_generation_seconds;
            pose_ranking_seconds_data[pair] = output.pose_ranking_seconds;
            first_dp_seconds_data[pair] = output.first_dp_seconds;
            raw_quotient_seconds_data[pair] = output.raw_quotient_seconds;
            raw_kabsch_seconds_data[pair] = output.raw_kabsch_seconds;
            refinement_bookkeeping_seconds_data[pair] =
                output.refinement_bookkeeping_seconds;
            refinement_dp_seconds_data[pair] = output.refinement_dp_seconds;
            refinement_kabsch_seconds_data[pair] =
                output.refinement_kabsch_seconds;
            final_selection_seconds_data[pair] = output.final_selection_seconds;
        }
        status_data[pair] = 0;
    }

    void write_error(int pair) {
        objective_data[pair] = std::numeric_limits<Scalar>::quiet_NaN();
        rmsd_data[pair] = std::numeric_limits<Scalar>::quiet_NaN();
        code_data[pair] = 0;
        matched_data[pair] = 0;
        raw_unique_data[pair] = 0;
        pose_count_data[pair] = 0;
        retained_data[pair] = 0;
        converged_data[pair] = 0;
        refinement_dp_data[pair] = 0;
        refinement_kabsch_data[pair] = 0;
        if (refinement_round_count > 0) {
            std::fill_n(
                refinement_dp_round_data
                    + static_cast<std::size_t>(pair) * refinement_round_count,
                refinement_round_count,
                std::uint16_t{0}
            );
            std::fill_n(
                refinement_kabsch_round_data
                    + static_cast<std::size_t>(pair) * refinement_round_count,
                refinement_round_count,
                std::uint16_t{0}
            );
        }
        if (audit_enabled) {
            std::fill_n(
                minimum_objective_code_round_data
                    + static_cast<std::size_t>(pair) * audit_round_count,
                audit_round_count,
                std::uint64_t{0}
            );
            std::fill_n(
                reference_hit_round_data
                    + static_cast<std::size_t>(pair) * audit_round_count,
                audit_round_count,
                std::uint8_t{0}
            );
        }
        if (diagnostics_enabled) {
            pose_generation_seconds_data[pair] = 0.0;
            pose_ranking_seconds_data[pair] = 0.0;
            first_dp_seconds_data[pair] = 0.0;
            raw_quotient_seconds_data[pair] = 0.0;
            raw_kabsch_seconds_data[pair] = 0.0;
            refinement_bookkeeping_seconds_data[pair] = 0.0;
            refinement_dp_seconds_data[pair] = 0.0;
            refinement_kabsch_seconds_data[pair] = 0.0;
            final_selection_seconds_data[pair] = 0.0;
        }
        status_data[pair] = 1;
    }

    py::dict result(
        double elapsed_seconds,
        int pair_count,
        int threads
    ) {
        int error_count = 0;
        for (int pair = 0; pair < pair_count; ++pair) {
            error_count += status_data[pair] != 0;
        }
        py::dict output;
        output["objective"] = std::move(objective);
        output["rmsd"] = std::move(rmsd);
        output["correspondence_code"] = std::move(correspondence_code);
        output["matched_length"] = std::move(matched_length);
        output["raw_unique_count"] = std::move(raw_unique_count);
        output["evaluated_pose_count"] = std::move(evaluated_pose_count);
        output["retained_correspondence_count"] =
            std::move(retained_correspondence_count);
        output["converged_correspondence_count"] =
            std::move(converged_correspondence_count);
        output["refinement_dp_evaluations"] =
            std::move(refinement_dp_evaluations);
        output["refinement_kabsch_evaluations"] =
            std::move(refinement_kabsch_evaluations);
        if (diagnostics_enabled) {
            output["refinement_dp_evaluations_by_round"] =
                std::move(refinement_dp_evaluations_by_round);
            output["refinement_kabsch_evaluations_by_round"] =
                std::move(refinement_kabsch_evaluations_by_round);
            output["pose_generation_seconds"] =
                std::move(pose_generation_seconds);
            output["pose_ranking_seconds"] = std::move(pose_ranking_seconds);
            output["first_dp_seconds"] = std::move(first_dp_seconds);
            output["raw_quotient_seconds"] = std::move(raw_quotient_seconds);
            output["raw_kabsch_seconds"] = std::move(raw_kabsch_seconds);
            output["refinement_bookkeeping_seconds"] =
                std::move(refinement_bookkeeping_seconds);
            output["refinement_dp_seconds"] = std::move(refinement_dp_seconds);
            output["refinement_kabsch_seconds"] =
                std::move(refinement_kabsch_seconds);
            output["final_selection_seconds"] =
                std::move(final_selection_seconds);
        }
        if (audit_enabled) {
            output["minimum_objective_correspondence_code_by_round"] =
                std::move(minimum_objective_correspondence_code_by_round);
            output["reference_state_hit_by_round"] =
                std::move(reference_state_hit_by_round);
        }
        output["status"] = std::move(status);
        output["elapsed_seconds"] = elapsed_seconds;
        output["pairs_per_second"] = pair_count / elapsed_seconds;
        output["pair_count"] = pair_count;
        output["error_count"] = error_count;
        output["threads"] = threads;
        output["diagnostics_enabled"] = diagnostics_enabled;
        output["audit_enabled"] = audit_enabled;
        return output;
    }
};

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
