import faulthandler
import tempfile
import unittest
from concurrent import futures
import threading
import numpy as np
from safetensors import TensorSpec, safe_open, serialize_file
from safetensors.numpy import load_file, save_file
import time
import os


class TestCase(unittest.TestCase):
    def test_serialize_file_releases_gil(self):
        """Test that serialize_file releases the GIL and can run concurrently."""
        # Create large numpy arrays to ensure serialization takes measurable time
        tensor_a = np.random.randn(2000, 20000).astype(np.float32)
        tensor_b = np.random.randint(0, 128, (20000, 2000), dtype=np.int8)

        tensor_data = {
            "tensor_a": TensorSpec(
                dtype=tensor_a.dtype.name,
                shape=tensor_a.shape,
                data=tensor_a,
            ),
            "tensor_b": TensorSpec(
                dtype=tensor_b.dtype.name,
                shape=tensor_b.shape,
                data=tensor_b,
            ),
        }

        num_threads = 4
        results = {}
        barrier = threading.Barrier(num_threads)
        file_names = [f"tmp_thread_{i}.safetensors" for i in range(num_threads)]

        def saving_thread(thread_id):
            file_name = file_names[thread_id]
            # Wait for all threads to be ready
            barrier.wait()
            start_time = time.monotonic()
            serialize_file(tensor_data, file_name)
            end_time = time.monotonic()
            results[thread_id] = (start_time, end_time)

        try:
            # Run multiple serialize_file calls concurrently
            with futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
                futs = [executor.submit(saving_thread, i) for i in range(num_threads)]
                for f in futs:
                    f.result()  # Raise any exceptions

            # Verify all threads completed
            self.assertEqual(len(results), num_threads)

            # Check that the threads actually ran concurrently by verifying
            # their execution windows overlap. If the GIL was held, threads
            # would run sequentially with no overlap.
            all_starts = [r[0] for r in results.values()]
            all_ends = [r[1] for r in results.values()]

            # The latest start should be before the earliest end if threads overlapped
            latest_start = max(all_starts)
            earliest_end = min(all_ends)

            # If GIL is released, threads run in parallel so latest_start < earliest_end
            # If GIL is NOT released, threads run sequentially so latest_start >= earliest_end
            self.assertLess(
                latest_start,
                earliest_end,
                f"Threads did not run concurrently - GIL may not be released. "
                f"Latest start: {latest_start}, Earliest end: {earliest_end}",
            )

            # Verify all output files are valid and contain correct data
            for file_name in file_names:
                loaded = load_file(file_name)
                np.testing.assert_array_equal(
                    loaded["tensor_a"],
                    tensor_a,
                    err_msg=f"tensor_a mismatch in {file_name}",
                )
                np.testing.assert_array_equal(
                    loaded["tensor_b"],
                    tensor_b,
                    err_msg=f"tensor_b mismatch in {file_name}",
                )
        finally:
            # Clean up all temporary files
            for file_name in file_names:
                if os.path.exists(file_name):
                    os.remove(file_name)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs a FIFO")
    def test_safe_open_releases_gil(self):
        """Opening a FIFO waits for its writer: this thread only becomes that
        writer if `safe_open` lets go of the GIL while it opens the file."""
        with tempfile.TemporaryDirectory() as tmp:
            fifo = os.path.join(tmp, "fifo")
            os.mkfifo(fifo)
            about_to_open = threading.Event()
            errors = []

            def opening():
                about_to_open.set()
                try:
                    safe_open(fifo, "np")
                except Exception as err:
                    errors.append(err)

            # fires from a C thread: a GIL that is never released cannot stop it
            faulthandler.dump_traceback_later(30, exit=True)
            thread = threading.Thread(target=opening)
            thread.start()
            about_to_open.wait()
            time.sleep(0.2)
            with open(fifo, "wb"):
                pass
            thread.join()
            faulthandler.cancel_dump_traceback_later()
            # a FIFO is no safetensors file
            self.assertEqual(len(errors), 1)

    def test_pread_get_tensor_and_slice_release_gil(self):
        """Test that pread get_tensor and get_slice release the GIL and run concurrently."""
        tensor = np.arange(50 * 1024 * 1024, dtype=np.uint32)
        slice_len = tensor.shape[0] // 2
        expected_slice = tensor[:slice_len]
        num_threads = 4

        with tempfile.TemporaryDirectory() as tmp:
            file_name = os.path.join(tmp, "pread_gil.safetensors")
            save_file({"tensor": tensor}, file_name)

            def assert_concurrent(read_fn, expected):
                windows = {}
                outputs = {}
                barrier = threading.Barrier(num_threads)

                def reading_thread(thread_id):
                    barrier.wait()
                    start_time = time.monotonic()
                    output = read_fn()
                    end_time = time.monotonic()
                    windows[thread_id] = (start_time, end_time)
                    outputs[thread_id] = output

                with futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
                    futs = [
                        executor.submit(reading_thread, i) for i in range(num_threads)
                    ]
                    for f in futs:
                        f.result()

                self.assertEqual(len(windows), num_threads)
                latest_start = max(start for start, _ in windows.values())
                earliest_end = min(end for _, end in windows.values())
                self.assertLess(
                    latest_start,
                    earliest_end,
                    f"Threads did not run concurrently - GIL may not be released. "
                    f"Latest start: {latest_start}, Earliest end: {earliest_end}",
                )
                for thread_id, output in outputs.items():
                    np.testing.assert_array_equal(
                        output,
                        expected,
                        err_msg=f"tensor mismatch in thread {thread_id}",
                    )

            with safe_open(file_name, framework="numpy", backend="pread") as f:
                assert_concurrent(lambda: f.get_tensor("tensor"), tensor)
                assert_concurrent(
                    lambda: f.get_slice("tensor")[:slice_len], expected_slice
                )


if __name__ == "__main__":
    unittest.main()
