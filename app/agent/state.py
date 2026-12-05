from pydantic import BaseModel, Field


class BookingState(BaseModel):
    client_id: str | None = None
    service_id: str | None = None
    professional_id: str | None = None
    start_at: str | None = None
    awaiting_confirmation: bool = False
    prepared_at_turn: int | None = None


class SessionData(BaseModel):
    messages: list[dict]
    booking: BookingState = Field(default_factory=BookingState)
    turn: int = 0
    last_appointment_id: str | None = None
