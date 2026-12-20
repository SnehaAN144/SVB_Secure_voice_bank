import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect


router = APIRouter()

MAX_ROOM_PARTICIPANTS = 2
MAX_ACTIVE_ROOMS = 200
MAX_SIGNALING_MESSAGE_BYTES = 65536  # 64 KB cap for SDP/ICE JSON frames


class ConnectionManager:

    def __init__(self):
        self.rooms: dict[str, list[WebSocket]] = {}

    async def connect(
        self,
        websocket: WebSocket,
        room_id: str
    ):
        await websocket.accept()

        if room_id not in self.rooms:
            if len(self.rooms) >= MAX_ACTIVE_ROOMS:
                await websocket.send_json({
                    "type": "room-limit",
                    "message": "Maximum active call rooms reached. Please try again later.",
                })
                await websocket.close(code=4002, reason="Room limit reached")
                return None
            self.rooms[room_id] = []

        if len(self.rooms[room_id]) >= MAX_ROOM_PARTICIPANTS:
            await websocket.send_json({
                "type": "room-full",
                "message": "This call room already has two active participants.",
            })
            await websocket.close(code=4001, reason="Room full")
            return None

        existing_connections = self.rooms[room_id].copy()
        self.rooms[room_id].append(websocket)
        return existing_connections

    def disconnect(
        self,
        websocket: WebSocket,
        room_id: str
    ):
        if room_id not in self.rooms:
            return

        if websocket in self.rooms[room_id]:
            self.rooms[room_id].remove(websocket)

        if not self.rooms[room_id]:
            del self.rooms[room_id]

    async def broadcast(
        self,
        message: dict,
        room_id: str,
        sender: WebSocket = None
    ):
        if room_id not in self.rooms:
            return

        dead: list[WebSocket] = []
        for connection in list(self.rooms[room_id]):
            if connection != sender:
                try:
                    await connection.send_json(message)
                except Exception:
                    dead.append(connection)

        for conn in dead:
            self.disconnect(conn, room_id)


manager = ConnectionManager()


@router.websocket("/ws/{room_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    room_id: str
):

    existing_connections = await manager.connect(
        websocket,
        room_id
    )
    if existing_connections is None:
        return

    print(
        f"WebRTC client joined room: {room_id} "
        f"(clients={len(existing_connections) + 1})"
    )

    try:
        # Tell the new client whether another peer exists
        if existing_connections:
            await websocket.send_json({
                "type": "peer-present",
                "room_id": room_id,
            })

            # Tell the existing peer that someone joined.
            await manager.broadcast(
                {
                    "type": "peer-joined",
                    "room_id": room_id,
                },
                room_id,
                websocket,
            )
        else:
            await websocket.send_json({
                "type": "waiting",
                "room_id": room_id,
            })

        # Handle signaling messages with defensive size check
        while True:
            raw_text = await websocket.receive_text()
            if len(raw_text.encode("utf-8")) > MAX_SIGNALING_MESSAGE_BYTES:
                await websocket.close(code=1009, reason="Signaling message too big")
                break
            message = json.loads(raw_text)
            message_type = message.get("type")

            if message_type in [
                "offer",
                "answer",
                "ice-candidate",
                "leave",
            ]:
                if message_type == "leave":
                    break
                await manager.broadcast(
                    message,
                    room_id,
                    websocket,
                )

    except WebSocketDisconnect:
        pass
    except Exception as error:
        print(f"WebRTC signaling error in room {room_id}: {error}")
    finally:
        manager.disconnect(websocket, room_id)
        print(
            f"WebRTC client left room: {room_id} "
            f"(remaining={len(manager.rooms.get(room_id, []))})"
        )
        # Tell remaining peer that the call ended.
        await manager.broadcast(
            {
                "type": "peer-left",
                "room_id": room_id,
            },
            room_id,
        )