
from django.db import models


class CrowdRecord(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    zone = models.CharField(max_length=50)
    people_count = models.PositiveIntegerField(default=0)
    crowd_level = models.CharField(max_length=20)

    def __str__(self):
        return f"{self.zone} - {self.crowd_level}"


class CrowdAlert(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    zone = models.CharField(max_length=50)
    people_count = models.PositiveIntegerField(default=0)
    message = models.TextField()
    status = models.CharField(max_length=20, default="ACTIVE")

    def __str__(self):
        return f"Alert - {self.zone}"


class MovementRecord(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    person_id = models.IntegerField()
    from_zone = models.CharField(max_length=50)
    to_zone = models.CharField(max_length=50)

    def __str__(self):
        return f"Person {self.person_id}: {self.from_zone} -> {self.to_zone}"
