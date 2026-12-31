package ai.zerobp.livingbody;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Byte-exact Java codec matching bridge/protocol.py (LBS1 / LBM1).
 * Every TCP frame is prefixed with a 4-byte little-endian uint32 payload length.
 */
public final class NerveProtocol {
    public static final byte[] MAGIC_SENSORY = new byte[]{'L', 'B', 'S', '1'};
    public static final byte[] MAGIC_MOTOR = new byte[]{'L', 'B', 'M', '1'};
    public static final int SENSORY_HEADER_BYTES = 27;
    public static final int MOTOR_PAYLOAD_BYTES = 44;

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
            float[] proprio8,
            float[] intero4
    ) {
        int fovBytes = (foveaW > 0 && foveaH > 0) ? (3 * foveaW * foveaH) : 0;
        int perBytes = (periphW > 0 && periphH > 0) ? (3 * periphW * periphH) : 0;
        int delBytes = (periphW > 0 && periphH > 0) ? (periphW * periphH) : 0;
        int audioDim = 0;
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

        ByteBuffer bb = ByteBuffer.wrap(reusableFrame).order(ByteOrder.LITTLE_ENDIAN);
        // 4-byte LE uint32 length prefix
        bb.putInt(payloadLen);
        // 27-byte LBS1 header: <4sQBHHHHHHH
        bb.put(MAGIC_SENSORY);
        bb.putLong(tickId);
        bb.put((byte) (sensoryPresent ? 1 : 0));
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
        if (payload[0] != MAGIC_MOTOR[0] || payload[1] != MAGIC_MOTOR[1]
                || payload[2] != MAGIC_MOTOR[2] || payload[3] != MAGIC_MOTOR[3]) {
            throw new IllegalArgumentException("Invalid LBM1 magic");
        }
        ByteBuffer bb = ByteBuffer.wrap(payload, 4, MOTOR_PAYLOAD_BYTES - 4).order(ByteOrder.LITTLE_ENDIAN);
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
        return cmd;
    }
}
