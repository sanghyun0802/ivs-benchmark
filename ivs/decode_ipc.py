import multiprocessing as mp
import queue
import threading
import time
from multiprocessing.shared_memory import SharedMemory

import cv2
import numpy as np

from .rtsp import receiver_threads
from .video import prepare_frame


def decode_process(settings, frame_count, names, slots, senders, stop, status):
    cv2.setNumThreads(1)
    channels = len(senders)
    size = settings["input_size"]
    capacity = settings["queue_size"]
    memory = SharedMemory(name=names)
    pictures = np.ndarray((channels, capacity, size, size, 3), np.uint8, buffer=memory.buf)
    write_index = [0] * channels
    errors, info = [], {}

    def publish(frame):
        channel = frame.camera
        sender = senders[channel]
        if slots[channel].acquire(block=False):
            slot = write_index[channel] % capacity
            start = time.perf_counter()
            image = prepare_frame(frame.image, size)
            frame.preprocess_ms = (time.perf_counter() - start) * 1000
            np.copyto(pictures[channel, slot], image)
            write_index[channel] += 1
        else:
            slot = None
            frame.ipc_dropped = True
        frame.image = None
        frame.ipc_sent = time.perf_counter()
        sender.send((slot, frame))

    try:
        workers = receiver_threads(channels, settings, frame_count, stop, publish, errors, info)
        while any(worker.is_alive() for worker in workers):
            if errors:
                stop.set()
            for worker in workers:
                worker.join(0.01)
    finally:
        status.put((errors, info))
        for sender in senders:
            sender.close()
        del pictures
        memory.close()


class DecoderProcess:
    def __init__(self, channels, settings, frame_count, callback, errors, info):
        ctx = mp.get_context("spawn")
        size = settings["input_size"]
        capacity = settings["queue_size"]
        shape = (channels, capacity, size, size, 3)
        self.memory = SharedMemory(create=True, size=int(np.prod(shape)))
        self.pictures = np.ndarray(shape, np.uint8, buffer=self.memory.buf)
        self.slots = [ctx.BoundedSemaphore(capacity) for _ in range(channels)]
        self.status = ctx.Queue()
        self.stop = ctx.Event()
        self.errors, self.info = errors, info
        receivers, senders = zip(*(ctx.Pipe(duplex=False) for _ in range(channels)))
        self.process = ctx.Process(
            target=decode_process,
            args=(settings, frame_count, self.memory.name, self.slots, senders, self.stop, self.status),
            name="rtsp-decoder-process",
        )
        self.process.start()
        for sender in senders:
            sender.close()

        def receive(channel, connection):
            try:
                with connection:
                    while True:
                        slot, frame = connection.recv()
                        frame.ipc_received = time.perf_counter()
                        if slot is not None:
                            try:
                                # The detection queue keeps its own copy after slot release.
                                frame.image = self.pictures[channel, slot].copy()
                            finally:
                                self.slots[channel].release()
                        callback(frame)
            except EOFError:
                pass
            except Exception as error:
                errors.append(f"IPC cam{channel+1:02}: {type(error).__name__}: {error}")

        self.readers = [threading.Thread(target=receive, args=(channel, connection), daemon=True,
                                         name=f"ipc-cam{channel+1:02}")
                        for channel, connection in enumerate(receivers)]
        for thread in self.readers:
            thread.start()

    def close(self):
        self.stop.set()
        self.process.join(8)
        if self.process.is_alive():
            self.errors.append("Decoder process failed to exit")
            self.process.terminate()
            self.process.join(3)
        for reader in self.readers:
            reader.join(3)
        try:
            errors, info = self.status.get(timeout=2)
            self.errors.extend(errors)
            self.info.update(info)
        except queue.Empty:
            self.errors.append(f"No decoder status received (exit code {self.process.exitcode})")
        if self.process.exitcode:
            self.errors.append(f"Decoder process exit code {self.process.exitcode}")
        del self.pictures
        self.memory.close()
        self.memory.unlink()
        self.status.close()
