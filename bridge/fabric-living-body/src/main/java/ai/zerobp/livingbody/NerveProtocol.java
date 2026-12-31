package ai.zerobp.livingbody;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Byte-exact Java codec matching bridge/protocol.py (LBS1 / LBM1 / LBM2).
 * Every TCP frame is prefixed with a 4-byte little-endian uint32 payload length.
 */
public final class NerveProtocol {
    public static final byte[] MAGIC_SENSORY = new byte[]{'L', 'B', 'S', '1'};
    public static final byte[] MAGIC_MOTOR = new byte[]{'L', 'B', 'M', '1'};
    public static final byte[] MAGIC_MOTOR_V2 = new byte[]{'L', 'B', 'M', '2'};
    public static final byte FLAG_SENSORY_PRESENT = 1;
    public static final byte FLAG_SUPPORTS_LBM2 = 2;
    public static final int SENSORY_HEADER_BYTES = 27;
    public static final int MOTOR_PAYLOAD_BYTES = 44;
    public static final int MOTOR_V2_PAYLOAD_BYTES = 52;

    public static final class MotorCommand {
        public long tickId;
        public float dYaw;
        public float dPitch;
        public float moveFb;
        public float moveLr;
        public float jump;
        public float sneak;
        public float attack;
        public float use;
        public short speakWordId = -1;
        public float speakGate = 0.0f;
    }

    private byte[] reusableFrame = new byte[0];

    public byte[] encodeSensoryFrame(
            long tickId,
            boolean sensoryPresent,
            byte[] foveaChw,
            int foveaW,
            int foveaH,
            byte[] periphChw,
            int periphW,
            int periphH,
            byte[] deltaHw,
            float[] audio32,
            float[] proprio8,
            float[] intero4
    ) {
        int fovBytes = (foveaW > 0 && foveaH > 0) ? (3 * foveaW * foveaH) : 0;
        int perBytes = (periphW > 0 && periphH > 0) ? (3 * periphW * periphH) : 0;
        int delBytes = (periphW > 0 && periphH > 0) ? (periphW * periphH) : 0;
        int audioDim = audio32 != null ? audio32.length : 0;
        int proprioDim = proprio8 != null ? proprio8.length : 0;
        int interoDim = intero4 != null ? intero4.length : 0;

        int payloadLen = SENSORY_HEADER_BYTES
                + fovBytes
                + perBytes
                + delBytes
                + (audioDim * 2)
                + (proprioDim * 4)
                + (interoDim * 4);
        int totalLen = 4 + payloadLen;
        if (reusableFrame.length != totalLen) {
            reusableFrame = new byte[totalLen];
        }

        byte flags = (byte) ((sensoryPresent ? FLAG_SENSORY_PRESENT : 0) | FLAG_SUPPORTS_LBM2);

        ByteBuffer bb = ByteBuffer.wrap(reusableFrame).order(ByteOrder.LITTLE_ENDIAN);
        // 4-byte LE uint32 length prefix
        bb.putInt(payloadLen);
        // 27-byte LBS1 header: <4sQBHHHHHHH
        bb.put(MAGIC_SENSORY);
        bb.putLong(tickId);
        bb.put(flags);
        bb.putShort((short) audioDim);
        bb.putShort((short) proprioDim);
        bb.putShort((short) interoDim);
        bb.putShort((short) foveaW);
        bb.putShort((short) foveaH);
        bb.putShort((short) periphW);
        bb.putShort((short) periphH);

        if (fovBytes > 0) bb.put(foveaChw, 0, fovBytes);
        if (perBytes > 0) bb.put(periphChw, 0, perBytes);
        if (delBytes > 0) bb.put(deltaHw, 0, delBytes);
        if (audio32 != null) {
            for (float v : audio32) {
                bb.putShort(Float.floatToFloat16(v));
            }
        }
        if (proprio8 != null) {
            for (float v : proprio8) bb.putFloat(v);
        }
        if (intero4 != null) {
            for (float v : intero4) bb.putFloat(v);
        }
        return reusableFrame;
    }

    public static MotorCommand decodeMotorPayload(byte[] payload, int len) {
        if (len < MOTOR_PAYLOAD_BYTES) {
            throw new IllegalArgumentException("Motor payload shorter than 44 bytes: " + len);
        }
        boolean isV1 = payload[0] == MAGIC_MOTOR[0] && payload[1] == MAGIC_MOTOR[1]
                && payload[2] == MAGIC_MOTOR[2] && payload[3] == MAGIC_MOTOR[3];
        boolean isV2 = payload[0] == MAGIC_MOTOR_V2[0] && payload[1] == MAGIC_MOTOR_V2[1]
                && payload[2] == MAGIC_MOTOR_V2[2] && payload[3] == MAGIC_MOTOR_V2[3];
        if (!isV1 && !isV2) {
            throw new IllegalArgumentException("Invalid LBM1/LBM2 magic");
        }
        if (isV2 && len < MOTOR_V2_PAYLOAD_BYTES) {
            throw new IllegalArgumentException("LBM2 payload shorter than 52 bytes: " + len);
        }
        ByteBuffer bb = ByteBuffer.wrap(payload, 4, len - 4).order(ByteOrder.LITTLE_ENDIAN);
        MotorCommand cmd = new MotorCommand();
        cmd.tickId = bb.getLong();
        cmd.dYaw = bb.getFloat();
        cmd.dPitch = bb.getFloat();
        cmd.moveFb = bb.getFloat();
        cmd.moveLr = bb.getFloat();
        cmd.jump = bb.getFloat();
        cmd.sneak = bb.getFloat();
        cmd.attack = bb.getFloat();
        cmd.use = bb.getFloat();
        if (isV2) {
            cmd.speakWordId = bb.getShort();
            cmd.speakGate = bb.getFloat();
            bb.getShort(); // reserved uint16
        } else {
            cmd.speakWordId = -1;
            cmd.speakGate = 0.0f;
        }
        return cmd;
    }
}
