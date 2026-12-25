import face_recognition
import os
import shutil

class PhotoOrganizer:
    def __init__(self, threshold=0.6):
        self.threshold = threshold
        
    def process_photos(self, reference_path, source_folder, output_folder):
        """Main processing function"""
        # Load reference image
        ref_image = face_recognition.load_image_file(reference_path)
        ref_encoding = face_recognition.face_encodings(ref_image)[0]

        # Create output directory
        os.makedirs(output_folder, exist_ok=True)

        # Process all images
        for filename in os.listdir(source_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(source_folder, filename)
                if self._contains_face(img_path, ref_encoding):
                    shutil.copy2(img_path, output_folder)

    def _contains_face(self, img_path, ref_encoding):
        """Check if image contains target face"""
        image = face_recognition.load_image_file(img_path)
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)

        for face_encoding in face_encodings:
            match = face_recognition.compare_faces(
                [ref_encoding], 
                face_encoding, 
                tolerance=self.threshold
            )
            if match[0]:
                return True
        return False