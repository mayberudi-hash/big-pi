import multiprocessing as mp
import random
import time
import math
import traceback
import queue
import os
import sys


def worker(samples: int, seed: int, output_queue: mp.Queue, worker_id: int) -> None:
    try:
        rng = random.Random(seed)
        inside = 0

        for _ in range(samples):
            x = rng.random()
            y = rng.random()
            if x * x + y * y <= 1.0:
                inside += 1

        output_queue.put({
            "ok": True,
            "worker_id": worker_id,
            "inside": inside,
            "samples": samples
        })

    except Exception as e:
        output_queue.put({
            "ok": False,
            "worker_id": worker_id,
            "error": str(e),
            "traceback": traceback.format_exc()
        })


def format_int(n: int) -> str:
    return f"{n:,}"


def safe_cpu_count() -> int:
    try:
        count = os.cpu_count()
        if count is None or count < 1:
            return 1
        return count
    except Exception:
        return 1


def cleanup_processes(processes: list[mp.Process], join_timeout: float = 2.0) -> None:
    for p in processes:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:
            pass

    for p in processes:
        try:
            p.join(timeout=join_timeout)
        except Exception:
            pass


def main() -> None:
    total_samples = 200_000_000
    cpu_count = safe_cpu_count()

    if total_samples < 1:
        print("total_samples must be at least 1")
        return

    if cpu_count < 1:
        cpu_count = 1

    if total_samples < cpu_count:
        cpu_count = total_samples

    print(f"Using {cpu_count} CPU cores")
    print(f"Total samples: {format_int(total_samples)}")

    samples_per_worker = total_samples // cpu_count
    remainder = total_samples % cpu_count

    output_queue = mp.Queue()
    processes: list[mp.Process] = []

    total_inside = 0
    total_done = 0
    completed_workers = 0
    failed_workers = 0

    start_time = time.time()

    try:
        for i in range(cpu_count):
            worker_samples = samples_per_worker + (1 if i < remainder else 0)
            seed = int(time.time_ns()) ^ (i * 104729)

            p = mp.Process(
                target=worker,
                args=(worker_samples, seed, output_queue, i),
                daemon=False
            )
            p.start()
            processes.append(p)

        while completed_workers + failed_workers < cpu_count:
            try:
                result = output_queue.get(timeout=15)

                if result.get("ok"):
                    inside = result["inside"]
                    done = result["samples"]
                    wid = result["worker_id"]

                    total_inside += inside
                    total_done += done
                    completed_workers += 1

                    current_pi = 4.0 * total_inside / total_done if total_done else 0.0
                    print(
                        f"[worker {wid}] done | "
                        f"progress: {completed_workers + failed_workers}/{cpu_count} workers | "
                        f"samples: {format_int(total_done)} | "
                        f"pi ≈ {current_pi:.12f}"
                    )
                else:
                    wid = result.get("worker_id", "?")
                    failed_workers += 1
                    print(f"[worker {wid}] FAILED: {result.get('error', 'Unknown error')}")
                    tb = result.get("traceback")
                    if tb:
                        print(tb)

            except queue.Empty:
                alive = sum(1 for p in processes if p.is_alive())
                print(f"Waiting for workers... alive={alive}, completed={completed_workers}, failed={failed_workers}")

                if alive == 0:
                    break

        for p in processes:
            try:
                p.join(timeout=1.0)
            except Exception:
                pass

    except KeyboardInterrupt:
        print("\nInterrupted by user. Cleaning up processes...")
        cleanup_processes(processes)

    except Exception as e:
        print(f"\nMain process error: {e}")
        print(traceback.format_exc())
        cleanup_processes(processes)

    finally:
        cleanup_processes(processes)

        elapsed = time.time() - start_time

        print("\n========== RESULT ==========")
        print(f"Completed workers : {completed_workers}")
        print(f"Failed workers    : {failed_workers}")
        print(f"Samples processed : {format_int(total_done)}")
        print(f"Elapsed time      : {elapsed:.2f} seconds")

        if total_done > 0:
            pi_estimate = 4.0 * total_inside / total_done
            error = abs(math.pi - pi_estimate)
            print(f"Estimated pi      : {pi_estimate:.15f}")
            print(f"Actual pi         : {math.pi:.15f}")
            print(f"Absolute error    : {error:.15f}")
        else:
            print("No valid samples were processed.")


if __name__ == "__main__":
    try:
        mp.freeze_support()
        main()
    except Exception as e:
        print(f"Fatal startup error: {e}")
        print(traceback.format_exc())
        sys.exit(1)
