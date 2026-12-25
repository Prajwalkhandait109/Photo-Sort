import argparse
from face_matcher import PhotoOrganizer

def main():
    parser = argparse.ArgumentParser(
        description='Photo Organizer - Find photos containing specific person')
    
    parser.add_argument('-r', '--reference', required=True, 
                       help='Path to reference photo')
    parser.add_argument('-s', '--source', required=True,
                       help='Source folder with event photos')
    parser.add_argument('-o', '--output', default='sorted_photos',
                       help='Output folder path')
    parser.add_argument('-t', '--threshold', type=float, default=0.6,
                       help='Face match threshold (0.5-1.0)')
    
    args = parser.parse_args()
    
    organizer = PhotoOrganizer(threshold=args.threshold)
    organizer.process_photos(
        args.reference,
        args.source,
        args.output
    )
    print(f"Processing complete! Check {args.output} folder.")

if __name__ == "__main__":
    main()