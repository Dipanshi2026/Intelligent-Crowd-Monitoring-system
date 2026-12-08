
from django.contrib import admin
from .models import CrowdRecord, CrowdAlert, MovementRecord

admin.site.register(CrowdRecord)
admin.site.register(CrowdAlert)
admin.site.register(MovementRecord)
