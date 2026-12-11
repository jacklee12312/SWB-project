"""Hold a temporary Windows system availability request on mains power for the supervised study."""
import ctypes
from datetime import datetime
import json
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
DEADLINE=datetime.fromisoformat("2026-12-11T08:30:00+08:00").timestamp()
class Power(ctypes.Structure):
    _fields_=[("ac",ctypes.c_ubyte),("flags",ctypes.c_ubyte),("percent",ctypes.c_ubyte),("saver",ctypes.c_ubyte),
              ("remaining",ctypes.c_uint32),("full",ctypes.c_uint32)]
def main():
    api=ctypes.windll.kernel32
    api.SetThreadExecutionState.argtypes=[ctypes.c_uint32]
    api.SetThreadExecutionState.restype=ctypes.c_uint32
    continuous=0x80000000
    requested=None
    try:
        while time.time()<DEADLINE and not (RAW/"stop-study").exists():
            state=Power()
            on_ac=bool(api.GetSystemPowerStatus(ctypes.byref(state)) and state.ac==1)
            if on_ac!=requested:
                if not api.SetThreadExecutionState(continuous|(1 if on_ac else 0)):
                    raise OSError("Temporary Windows availability request failed")
                requested=on_ac
                print(json.dumps(dict(time=time.time(),on_ac=on_ac,system_required=on_ac)),flush=True)
            time.sleep(min(45,max(0,DEADLINE-time.time())))
    finally:
        api.SetThreadExecutionState(continuous)
if __name__=="__main__":main()

