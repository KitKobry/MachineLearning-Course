import random
from locust import HttpUser, task, between


class FashionMnistUser(HttpUser):
    wait_time = between(0.05, 0.2)

    def on_start(self):
        self.image = [[random.random() for _ in range(28)] for _ in range(28)]

    @task
    def predict(self):
        self.client.post(
            "/predict",
            json={"image": self.image},
            name="/predict",
        )
