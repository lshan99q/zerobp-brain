package ai.zerobp.livingbody;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;

/**
 * Strict 1:1 lockstep TCP client for LivingBrainDaemon (4-byte LE uint32 length prefix).
 */
public final class NerveClient {
    private Socket socket;
    private DataInputStream in;
    private OutputStream out;
    private long lastReconnectAttemptMs = 0L;
    private final byte[] lenBuf = new byte[4];
    private final byte[] motorBuf = new byte[NerveProtocol.MOTOR_V2_PAYLOAD_BYTES];

    public boolean isConnected() {
        return socket != null && socket.isConnected() && !socket.isClosed();
    }

    public void close() {
        if (socket != null) {
            try {
                socket.close();
            } catch (IOException ignored) {
            }
        }
        socket = null;
        in = null;
        out = null;
    }

    private boolean ensureConnected(BodyConfig cfg) {
        if (isConnected()) return true;
        long now = System.currentTimeMillis();
        if (now - lastReconnectAttemptMs < 1000L) {
            return false;
        }
        lastReconnectAttemptMs = now;
        try {
            Socket s = new Socket();
            s.connect(new InetSocketAddress(cfg.brainHost, cfg.brainPort), cfg.socketTimeoutMs);
            s.setTcpNoDelay(true);
            s.setSoTimeout(cfg.socketTimeoutMs);
            this.socket = s;
            this.in = new DataInputStream(s.getInputStream());
            this.out = s.getOutputStream();
            return true;
        } catch (IOException e) {
            close();
            return false;
        }
    }

    public NerveProtocol.MotorCommand exchange(byte[] framedLbs1, BodyConfig cfg) {
        if (!ensureConnected(cfg)) {
            return null;
        }
        try {
            out.write(framedLbs1);
            out.flush();
            in.readFully(lenBuf);
            int payloadLen = (lenBuf[0] & 0xFF)
                    | ((lenBuf[1] & 0xFF) << 8)
                    | ((lenBuf[2] & 0xFF) << 16)
                    | ((lenBuf[3] & 0xFF) << 24);
            if (payloadLen != NerveProtocol.MOTOR_PAYLOAD_BYTES
                    && payloadLen != NerveProtocol.MOTOR_V2_PAYLOAD_BYTES) {
                throw new IOException("Unexpected LBM1/LBM2 length: " + payloadLen);
            }
            in.readFully(motorBuf, 0, payloadLen);
            return NerveProtocol.decodeMotorPayload(motorBuf, payloadLen);
        } catch (IOException e) {
            close();
            return null;
        }
    }
}
