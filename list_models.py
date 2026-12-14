from groq import Groq
from app.config import settings

for m in Groq(api_key=settings.groq_api_key).models.list().data:
    print(m.id)