from django.urls import path
from . import views

# urlpatterns = [
#     path("", views.home, name="home"),
#     path("chat/", views.chat, name="chat"),
# ]
# urls.py
urlpatterns = [
    path('', views.home, name='home'),
    path('chat/', views.chat, name='chat'),
    path('clear/', views.clear_conversation, name='clear'),  # Optional
    path('stats/', views.get_conversation_stats, name='stats'),  # Optional
]