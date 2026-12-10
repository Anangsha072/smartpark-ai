
#!/usr/bin/env python3

"""
SmartPark AI - Parking Slot Availability Detection
Powered by YOLO11 and OpenCV
"""

import argparse
import logging
import sys
from pathlib import Path

from app.services.processor import ParkingProcessor


BASE_DIR = Path(__file__).resolve().parent

VIDEO_DIR = BASE_DIR / "videos"
IMAGE_DIR = BASE_DIR / "images"

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            BASE_DIR / "parking_detection.log",
            encoding="utf-8"
        )
    ]
)

logger = logging.getLogger(__name__)


def print_banner():

    banner = """
    ==========================================================
                    SMARTPARK AI
             PARKING SLOT AVAILABILITY DETECTION
    ==========================================================

                   Powered by YOLO11
                       OpenCV

    ==========================================================
    """

    print(banner)


def validate_file(file_path, file_type="file"):

    if not file_path:
        print(f"Error: Please provide a {file_type} path.")
        return False

    path = Path(file_path)

    if not path.is_absolute():
        path = BASE_DIR / path

    if not path.exists():

        logger.error("%s not found: %s", file_type, path)

        print(f"Error: {file_type.capitalize()} not found:")
        print(path)

        return False

    if not path.is_file():

        print(f"Error: The supplied {file_type} is not a file.")
        return False

    if not path.stat().st_size:

        print(f"Error: The supplied {file_type} is empty.")
        return False

    return True


def main():

    print_banner()

    parser = argparse.ArgumentParser(
        description="SmartPark AI Parking Availability Detection"
    )

    parser.add_argument(
        "--image",
        "-i",
        type=str,
        help="Path to parking lot image"
    )

    parser.add_argument(
        "--video",
        "-v",
        type=str,
        help="Path to parking lot video"
    )

    parser.add_argument(
        "--mode",
        "-m",
        choices=["image", "video", "both"],
        default=None,
        help="Processing mode"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging"
    )

    parser.add_argument(
        "--version",
        action="version",
        version="SmartPark AI v1.0"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Determine processing mode.
    if args.image and args.video:
        mode = "both"

    elif args.video:
        mode = "video"

    elif args.image:
        mode = "image"

    elif args.mode:
        mode = args.mode

    else:
        parser.error(
            "Provide --image or --video, or specify --mode."
        )

    # Validate required inputs.
    if mode in ["image", "both"]:

        if not validate_file(args.image, "image"):
            return 1

    if mode in ["video", "both"]:

        if not validate_file(args.video, "video"):
            return 1

    try:

        logger.info("Starting SmartPark AI")

        print("\nInitializing parking availability detector...")

        processor = ParkingProcessor()

        print("Detector initialized successfully.")

        # Image processing.
        if mode in ["image", "both"]:

            print("\nProcessing parking image...")

            image_result = processor.process_image(
                args.image
            )

            print("\nIMAGE RESULTS")

            for key, value in image_result.items():
                print(f"{key}: {value}")

        # Video processing.
        if mode in ["video", "both"]:

            print("\nProcessing parking video...")

            video_result = processor.process_video(
                args.video
            )

            print("\nVIDEO RESULTS")

            for key, value in video_result.items():
                print(f"{key}: {value}")

        print("\nSmartPark processing completed successfully.")

        print("\nReports saved in:")
        print(BASE_DIR / "reports")

        print("\nAnnotated outputs saved in:")
        print(BASE_DIR / "outputs")

        logger.info("Processing completed successfully")

        return 0

    except KeyboardInterrupt:

        logger.warning("Processing interrupted by user")

        print("\nProcessing interrupted.")

        return 0

    except FileNotFoundError as error:

        logger.error("File not found: %s", error)

        print(f"\nFile error: {error}")

        return 1

    except Exception as error:

        logger.exception("Unexpected error")

        print(f"\nUnexpected error: {error}")
        print("Check parking_detection.log for details.")

        return 1


if __name__ == "__main__":
    sys.exit(main())
