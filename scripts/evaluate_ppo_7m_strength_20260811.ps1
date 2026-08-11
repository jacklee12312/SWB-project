param(
    [ValidateRange(1, 6)][int]$ParallelJobs = 3
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = "E:\anaconda\python.exe"
$reportRelative = "data/reports/league_training/scale_5m/final_7m_strength"
$reportRoot = Join-Path $projectRoot ($reportRelative -replace "/", "\")
$statusPath = Join-Path $reportRoot "run_status.json"
$summaryPath = Join-Path $reportRoot "summary.json"
$manifestPath = Join-Path $reportRoot "manifest.json"
$launcherLog = Join-Path $reportRoot "launcher.log"
$pidPath = Join-Path $reportRoot "runner.pid"
$masterSeed = 20262001
$seeds = @("20260903", "20260904", "20260905", "20260906", "20260907", "20260908")
$jobs = [System.Collections.Generic.List[object]]::new()
$completedRows = [System.Collections.Generic.List[object]]::new()
$running = [System.Collections.Generic.List[object]]::new()
$startedAt = [DateTimeOffset]::Now.ToString("o")

function G8-Checkpoint([string]$Seed) {
    return "data/checkpoints/ppo_league_scale_5m/generation_008/seed_$Seed/final.pt"
}

function G2-Checkpoint([string]$Seed) {
    return "data/checkpoints/ppo_evolving_league/generation_002/seed_$Seed/final.pt"
}

for ($left = 0; $left -lt $seeds.Count; $left++) {
    for ($right = $left + 1; $right -lt $seeds.Count; $right++) {
        $learner = $seeds[$left]
        $opponent = $seeds[$right]
        $jobs.Add([pscustomobject][ordered]@{
            job_id = "g8_${learner}__vs__g8_${opponent}"
            group = "g8_internal"
            learner_id = "g8_seed_$learner"
            opponent_id = "g8_seed_$opponent"
            learner_checkpoint = G8-Checkpoint $learner
            opponent_kind = "historical"
            opponent_checkpoint = G8-Checkpoint $opponent
            seed_count = 2
            games = 196
            output = "$reportRelative/internal/seed_${learner}_vs_${opponent}.json"
        })
    }
}

foreach ($learner in $seeds) {
    foreach ($opponent in $seeds) {
        $jobs.Add([pscustomobject][ordered]@{
            job_id = "g8_${learner}__vs__g2_${opponent}"
            group = "g8_vs_frozen_g2"
            learner_id = "g8_seed_$learner"
            opponent_id = "g2_seed_$opponent"
            learner_checkpoint = G8-Checkpoint $learner
            opponent_kind = "historical"
            opponent_checkpoint = G2-Checkpoint $opponent
            seed_count = 1
            games = 98
            output = "$reportRelative/vs_g2/seed_${learner}_vs_${opponent}.json"
        })
    }
}

foreach ($learner in $seeds) {
    $jobs.Add([pscustomobject][ordered]@{
        job_id = "g8_${learner}__vs__heuristic_v1"
        group = "g8_vs_heuristic_v1"
        learner_id = "g8_seed_$learner"
        opponent_id = "heuristic_v1"
        learner_checkpoint = G8-Checkpoint $learner
        opponent_kind = "heuristic_v1"
        opponent_checkpoint = $null
        seed_count = 1
        games = 98
        output = "$reportRelative/vs_heuristic/seed_${learner}_vs_heuristic_v1.json"
    })
}

function Write-Log([string]$Message) {
    Add-Content -LiteralPath $launcherLog -Encoding utf8 -Value (
        "{0} {1}" -f [DateTimeOffset]::Now.ToString("o"), $Message
    )
}

function Write-JsonAtomic([string]$Path, [object]$Payload, [int]$Depth = 8) {
    $temporary = "$Path.tmp"
    $Payload | ConvertTo-Json -Depth $Depth | Set-Content -LiteralPath $temporary -Encoding utf8
    Move-Item -LiteralPath $temporary -Destination $Path -Force
}

function Total-Games([object[]]$Rows) {
    return [int](($Rows | Measure-Object -Property games -Sum).Sum)
}

function Write-Progress([string]$State, [string]$ErrorMessage = "") {
    $completed = @($completedRows)
    $active = @($running | ForEach-Object { $_.job.job_id })
    $completedIds = @($completed | ForEach-Object { $_.job_id })
    $queued = @($jobs | Where-Object {
        $_.job_id -notin $completedIds -and $_.job_id -notin $active
    } | ForEach-Object { $_.job_id })
    Write-JsonAtomic -Path $summaryPath -Depth 10 -Payload ([ordered]@{
        schema_version = 1
        report_kind = "ppo_7m_strength_evaluation_progress"
        state = $State
        master_seed = $masterSeed
        completed_job_count = $completed.Count
        expected_job_count = $jobs.Count
        completed_game_count = Total-Games $completed
        expected_game_count = Total-Games @($jobs)
        rows = $completed
        updated_at = [DateTimeOffset]::Now.ToString("o")
    })
    Write-JsonAtomic -Path $statusPath -Depth 6 -Payload ([ordered]@{
        schema_version = 1
        state = $State
        runner_pid = $PID
        parallel_jobs = $ParallelJobs
        active_jobs = $active
        completed_job_count = $completed.Count
        expected_job_count = $jobs.Count
        completed_game_count = Total-Games $completed
        expected_game_count = Total-Games @($jobs)
        queued_jobs = $queued
        started_at = $startedAt
        updated_at = [DateTimeOffset]::Now.ToString("o")
        error = $ErrorMessage
    })
}

function Read-Result([object]$Job, [double]$ElapsedSeconds) {
    $absoluteOutput = Join-Path $projectRoot ($Job.output -replace "/", "\")
    $report = Get-Content -Raw -LiteralPath $absoluteOutput | ConvertFrom-Json
    if ([int]$report.metrics.games -ne [int]$Job.games) {
        throw "$($Job.job_id) produced $($report.metrics.games), expected $($Job.games) games"
    }
    return [pscustomobject][ordered]@{
        job_id = $Job.job_id
        group = $Job.group
        learner_id = $Job.learner_id
        opponent_id = $Job.opponent_id
        games = [int]$report.metrics.games
        win_rate = [double]$report.metrics.win_rate
        confidence_interval_95 = @($report.metrics.confidence_interval_95)
        relative_elo = [double]$report.metrics.elo_relative
        side_win_rates = $report.metrics.side_win_rates
        average_turn = [double]$report.metrics.average_turn
        average_agent_steps = [double]$report.metrics.average_agent_steps
        truncated = [int]$report.metrics.truncated
        illegal_actions = [int]$report.metrics.illegal_actions
        action_mask_mismatches = [int]$report.metrics.action_mask_mismatches
        per_matchup = $report.metrics.per_matchup
        elapsed_seconds = $ElapsedSeconds
        report = $Job.output
    }
}

function Start-Evaluation([object]$Job) {
    $absoluteOutput = Join-Path $projectRoot ($Job.output -replace "/", "\")
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $absoluteOutput) | Out-Null
    $log = [IO.Path]::ChangeExtension($absoluteOutput, ".log")
    $stderr = [IO.Path]::ChangeExtension($absoluteOutput, ".stderr.log")
    $arguments = @(
        "-m", "scripts.evaluate_ppo", $Job.learner_checkpoint,
        "--seed-count", [string]$Job.seed_count,
        "--max-agent-steps", "512",
        "--master-seed", [string]$masterSeed,
        "--device", "cuda",
        "--classes", "1", "2", "3", "4", "5", "6", "7",
        "--full-matchup-matrix",
        "--opponent", $Job.opponent_kind
    )
    if ($null -ne $Job.opponent_checkpoint) {
        $arguments += @("--opponent-checkpoint", $Job.opponent_checkpoint)
    }
    $arguments += @("--output", $Job.output)
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $projectRoot `
        -RedirectStandardOutput $log -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
    return [pscustomobject]@{
        job = $Job
        process = $process
        stopwatch = [Diagnostics.Stopwatch]::StartNew()
    }
}

New-Item -ItemType Directory -Force -Path $reportRoot | Out-Null
Set-Content -LiteralPath $pidPath -Encoding ascii -Value $PID
Set-Location -LiteralPath $projectRoot

try {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python not found: $python"
    }
    if ($jobs.Count -ne 57 -or (Total-Games @($jobs)) -ne 7056) {
        throw "Evaluation topology mismatch: jobs=$($jobs.Count), games=$(Total-Games @($jobs))"
    }
    foreach ($job in $jobs) {
        foreach ($checkpoint in @($job.learner_checkpoint, $job.opponent_checkpoint)) {
            if ($null -ne $checkpoint -and -not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
                throw "Checkpoint not found: $checkpoint"
            }
        }
    }
    $manifest = [ordered]@{
        schema_version = 1
        report_kind = "ppo_7m_strength_evaluation_manifest"
        purpose = "rank the six final 7M models and measure them against frozen G2 plus heuristic_v1"
        immutable = $true
        master_seed = $masterSeed
        seed_partition = "final evaluation only; forbidden for PFSP, tuning, or early stopping"
        max_agent_steps = 512
        class_ids = @(1, 2, 3, 4, 5, 6, 7)
        full_matchup_matrix = $true
        mirrored_player_positions = $true
        parallel_jobs = $ParallelJobs
        groups = [ordered]@{
            g8_internal = [ordered]@{ jobs = 15; games_per_job = 196; games = 2940 }
            g8_vs_frozen_g2 = [ordered]@{ jobs = 36; games_per_job = 98; games = 3528 }
            g8_vs_heuristic_v1 = [ordered]@{ jobs = 6; games_per_job = 98; games = 588 }
        }
        jobs = @($jobs)
        created_at = $startedAt
    }
    if (Test-Path -LiteralPath $manifestPath) {
        $existing = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
        if (($existing.jobs.Count -ne 57) -or ([int]$existing.master_seed -ne $masterSeed)) {
            throw "Existing manifest is incompatible: $manifestPath"
        }
    } else {
        Write-JsonAtomic -Path $manifestPath -Payload $manifest -Depth 10
    }

    foreach ($job in $jobs) {
        $absoluteOutput = Join-Path $projectRoot ($job.output -replace "/", "\")
        if (Test-Path -LiteralPath $absoluteOutput -PathType Leaf) {
            $completedRows.Add((Read-Result -Job $job -ElapsedSeconds 0.0))
        }
    }
    Write-Log "Starting/resuming 57-job, 7056-game final 7M strength evaluation with parallel_jobs=$ParallelJobs."
    Write-Progress -State "running"

    while ($completedRows.Count -lt $jobs.Count) {
        $completedIds = @($completedRows | ForEach-Object { $_.job_id })
        $activeIds = @($running | ForEach-Object { $_.job.job_id })
        while ($running.Count -lt $ParallelJobs) {
            $next = $jobs | Where-Object {
                $_.job_id -notin $completedIds -and $_.job_id -notin $activeIds
            } | Select-Object -First 1
            if ($null -eq $next) { break }
            Write-Log "Starting $($next.job_id)."
            $running.Add((Start-Evaluation $next))
            $activeIds += $next.job_id
            Write-Progress -State "running"
        }

        Start-Sleep -Milliseconds 500
        foreach ($active in @($running)) {
            if (-not $active.process.HasExited) { continue }
            $active.stopwatch.Stop()
            if ($active.process.ExitCode -ne 0) {
                throw "$($active.job.job_id) exited $($active.process.ExitCode)"
            }
            $completedRows.Add((Read-Result -Job $active.job -ElapsedSeconds $active.stopwatch.Elapsed.TotalSeconds))
            [void]$running.Remove($active)
            Write-Log ("Completed {0}: win_rate={1:P2}, elapsed={2:N1}s." -f `
                $active.job.job_id, $completedRows[-1].win_rate, $active.stopwatch.Elapsed.TotalSeconds)
            Write-Progress -State "running"
        }
    }

    Write-Progress -State "completed"
    Write-Log "Completed all 57 jobs and 7056 games."
}
catch {
    Write-Progress -State "failed" -ErrorMessage ("{0}: {1}" -f $_.Exception.GetType().Name, $_.Exception.Message)
    Write-Log "FAILED: $($_.Exception.Message)"
    exit 1
}
