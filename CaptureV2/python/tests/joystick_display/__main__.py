import argparse
from collections import Counter
from contextlib import ExitStack
import time

from recorder.display import Screen, open_panel
from recorder.joystick import Joystick


def main():
    parser = argparse.ArgumentParser(description="Test the USB joystick and SPI panel together")
    parser.add_argument("--port", help="USB joystick serial port")
    args = parser.parse_args()
    counts = Counter()
    try:
        with ExitStack() as resources:
            panel = open_panel(resources)
            screen = Screen(panel.buffer)
            joystick = resources.enter_context(Joystick(args.port))
            while True:
                for action in joystick.actions():
                    counts[action] += 1
                    print(action, joystick.reading, flush=True)
                screen.joystick(joystick.reading, joystick.device, counts)
                panel.update()
                time.sleep(0.06)
    except KeyboardInterrupt:
        print(f"Observed {counts['up']} up, {counts['down']} down and {counts['press']} press actions")


if __name__ == "__main__":
    main()
