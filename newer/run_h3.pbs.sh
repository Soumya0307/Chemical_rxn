#!/bin/bash
#PBS -N h3_test
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=00:10:00
#PBS -j oe
#PBS -m ae
#PBS -M soumya.sarkar@student.uts.edu.au

set -eu
script_path=${BASH_SOURCE[0]:-}
if [[ -n "$script_path" && "$script_path" != /* ]]; then
    script_path="$PWD/$script_path"
fi
if [[ -n "${PBS_O_WORKDIR:-}" && -f "$PBS_O_WORKDIR/entire_rxn_with_circuit.py" ]]; then
    cd "$PBS_O_WORKDIR"
elif [[ -n "$script_path" && -f "$(dirname "$script_path")/entire_rxn_with_circuit.py" ]]; then
    cd "$(dirname "$script_path")"
else
    cd "$HOME/altair_stage/newer"
fi

if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
else
    python=python3
fi

job_id="${PBS_JOBID:-manual.$$}"
reaction="${REACTION:-H3}"
config_name="pipeline_config.json"
case "$reaction" in
    H3) ;;
    H_HF)     input_folder='01_H+HF' ;;
    H_C2H4)   input_folder='02_H+C2H4' ;;
    O_H2)     input_folder='03_O+H2' ;;
    OH_H2)    input_folder='04_OH+H2' ;;
    NH2_CH4)  input_folder='05_NH2+CH4' ;;
    H_N2)     input_folder='06_H+N2' ;;
    HCN_HNC|HCN_HNC_CAS44)
        input_folder='07_HCN-HNC'
        if [[ "$reaction" == HCN_HNC_CAS44 ]]; then
            config_name='pipeline_config_CAS44.json'
        fi
        ;;
    *)
        echo "Unknown REACTION '$reaction'. Choose H3, H_HF, H_C2H4, O_H2, OH_H2, NH2_CH4, H_N2, HCN_HNC or HCN_HNC_CAS44." >&2
        exit 2
        ;;
esac
if [[ "$reaction" == H3 ]]; then
    log="h3_test.$job_id.log"
    outdir="$PWD/rxn_outputs/$job_id"
else
    log="run.log"
    outdir="$PWD/rxn_outputs/$reaction/$job_id"
fi
echo "$reaction job $job_id: $outdir"
mkdir -p "$outdir"
echo "Run log: $outdir/$log"
exec > "$outdir/$log" 2>&1
trap 'job_status=$?; if (( job_status != 0 )); then echo "$reaction job failed (exit code $job_status). See the error above."; fi' EXIT
echo "Results directory: $outdir"

# Also expose the same log at the path used by earlier runs.
if [[ "$reaction" == H3 ]]; then
    if [[ ! "$log" -ef "$outdir/$log" ]]; then
        ln -f "$outdir/$log" "$log" || echo "Run log is available at $outdir/$log"
    fi
    # PBS can also feed the script to Bash on standard input.
    if [[ ! -f "$script_path" ]]; then
        script_path="$PWD/run_h3.pbs.sh"
    fi
    cp "$script_path" "$outdir/run_h3.$job_id.pbs.sh" ||
        echo "Could not archive the script from $script_path."
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
echo "Compute host: $(hostname)"
"$python" --version
if ! "$python" -c 'import numpy, scipy, cirq, openfermion, pyscf, matplotlib'; then
    echo "The reaction driver needs NumPy, SciPy, Cirq, OpenFermion, PySCF and Matplotlib."
    echo "Install them in newer/.venv on Cetus, then resubmit this job."
    exit 1
fi

# With no REACTION override, run the original two-geometry H3 test.
run_args=(--small-example)
if [[ "$reaction" != H3 ]]; then
    # Chemistry JSON files and trajectories share the driver's reaction_data directory.
    # LADDER_ROOT can point to an alternate staging root containing reaction_data/.
    ladder_root="${LADDER_ROOT:-$PWD}"
    if [[ ! -d "$ladder_root" ]]; then
        echo "Cannot find $ladder_root. Set LADDER_ROOT to the directory containing reaction_data/."
        exit 2
    fi
    ladder_root="$(cd "$ladder_root" && pwd)"
    input_dir="$ladder_root/reaction_data/$input_folder"
    config="$input_dir/$config_name"
    trajectory="$input_dir/ts_irc_IRC_Full_trj.xyz"
    if [[ ! -r "$config" || ! -r "$trajectory" ]]; then
        echo "Missing $config_name or ts_irc_IRC_Full_trj.xyz in $input_dir"
        exit 2
    fi
    applications="${N_APPLICATIONS:-4}"
    if [[ ! "$applications" =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "N_APPLICATIONS must be a nonnegative integer."
        exit 2
    fi
    # The JSON supplies the frame range, spin sector and simulation/resource mode.
    # Pass the resolved XYZ path so alternate LADDER_ROOT locations work too.
    run_args+=(--config "$config" --xyz-trajectory "$trajectory" --n-applications "$applications")
fi
command_args=("$python" -u entire_rxn_with_circuit.py "${run_args[@]}"
    --save-outputs at_end --outdir "$outdir")
printf 'Command:'
LC_ALL=C printf ' %q' "${command_args[@]}"
printf '\n'
"${command_args[@]}"
printf 'Saved %s\n' "$outdir"/*.csv "$outdir"/*.png
echo "$reaction run completed successfully. Results saved in $outdir"
