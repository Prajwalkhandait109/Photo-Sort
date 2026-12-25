import face_recognition_models

print("Model paths exist:")
print("dlib_face:", face_recognition_models.pose_predictor_model_location())
print("shape_5:", face_recognition_models.pose_predictor_five_point_model_location())
print("shape_68:", face_recognition_models.pose_predictor_sixty_eight_point_model_location())
print("face_rec:", face_recognition_models.face_recognition_model_location())