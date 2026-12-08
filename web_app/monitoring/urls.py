
from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),

    path('api/crowd-data/', views.crowd_data, name='crowd_data'),

    path('api/receive-crowd-data/', views.receive_crowd_data, name='receive_crowd_data'),

    path('api/receive-movement/', views.receive_movement_data, name='receive_movement_data'),

    path('camera-frame/', views.camera_frame, name='camera_frame'),

    path('api/upload-recorded-video/', views.upload_recorded_video, name='upload_recorded_video'),
    path('api/recorded-video-status/<str:job_id>/', views.recorded_video_status, name='recorded_video_status'),
    path('recorded-video/<str:job_id>/', views.processed_recorded_video, name='processed_recorded_video'),
]
