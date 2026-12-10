import argparse
from app.core.config import SLOTS_FILE
from app.detection.slot_selector import ParkingSlotSelector

parser = argparse.ArgumentParser(description="Select parking slots on a reference image.")
parser.add_argument("--image", default="images/parking.jpg", help="Reference parking image")
args = parser.parse_args()

selector = ParkingSlotSelector(args.image, SLOTS_FILE)
selector.run()
