"""A real payload can start once the correct allocation acknowledges it, under a bounded wait."""
from pathlib import Path
import tempfile
import threading
import time
import unittest

from cloud_boot import await_payload


class StagingTests(unittest.TestCase):
    def test_queue_and_delivery_share_one_ticket(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            def upload():
                limit=time.time()+2
                while not (root/"swb-research-marker").exists() and time.time()<limit:time.sleep(.005)
                time.sleep(.01)
                (root/"swb-research-ready").write_text((root/"swb-research-marker").read_text())
            writer=threading.Thread(target=upload);writer.start()
            await_payload(root,"session+source-digest",time.time()+2,.005)
            writer.join(2)
            self.assertFalse(writer.is_alive())

    def test_no_delivery_and_other_allocation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaises(TimeoutError):await_payload(root,"expected",time.time()+.02,.005)
            (root/"swb-research-ready").write_text("different")
            with self.assertRaises(RuntimeError):await_payload(root,"expected",time.time()+.1,.005)


if __name__=="__main__":unittest.main()
