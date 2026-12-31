package ai.zerobp.livingbody;

import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * 32-word grounded infant proto-language lexicon.
 * Strictly synchronized index-for-index with contracts/protolang.py.
 */
public final class ProtoLang {
    public static final int VOCAB_SIZE = 32;

    public static final String[] ZH_WORDS = new String[]{
            "你", "我", "来", "走", "吃", "苹果", "水", "上",
            "树", "木", "土", "挖", "放", "亮", "黑", "火把",
            "痛", "饿", "好", "不", "看", "停", "跳", "家",
            "怕", "冷", "热", "大", "小", "要", "给", "嗨"
    };

    public static final String[] EN_WORDS = new String[]{
            "you", "me", "come", "go", "eat", "apple", "water", "up",
            "tree", "wood", "dirt", "dig", "place", "light", "dark", "torch",
            "hurt", "hungry", "good", "no", "look", "stop", "jump", "home",
            "scared", "cold", "hot", "big", "small", "want", "give", "hi"
    };

    private static final Map<String, Integer> EN_TO_ID = new HashMap<>();

    static {
        for (int i = 0; i < VOCAB_SIZE; i++) {
            EN_TO_ID.put(EN_WORDS[i], i);
        }
    }

    private ProtoLang() {}

    public static String wordForId(int id) {
        if (id < 0 || id >= VOCAB_SIZE) return null;
        return ZH_WORDS[id];
    }

    /**
     * Match bilingual ZH/EN proto-language words from incoming peer chat text
     * and set matched auditory echo channels in audio32 to 1.0f.
     * Returns number of matched words.
     */
    public static int matchInto(String text, float[] audio32) {
        if (text == null || text.isEmpty() || audio32 == null || audio32.length < VOCAB_SIZE) {
            return 0;
        }
        int hits = 0;
        // 1) Chinese substring match
        for (int i = 0; i < VOCAB_SIZE; i++) {
            if (text.contains(ZH_WORDS[i])) {
                audio32[i] = 1.0f;
                hits++;
            }
        }
        // 2) English ASCII whole-token match (case-insensitive)
        String lower = text.toLowerCase(Locale.ROOT);
        int n = lower.length();
        int start = -1;
        for (int i = 0; i <= n; i++) {
            char c = (i < n) ? lower.charAt(i) : ' ';
            boolean isAlpha = (c >= 'a' && c <= 'z');
            if (isAlpha) {
                if (start < 0) start = i;
            } else if (start >= 0) {
                String tok = lower.substring(start, i);
                Integer id = EN_TO_ID.get(tok);
                if (id != null) {
                    audio32[id] = 1.0f;
                    hits++;
                }
                start = -1;
            }
        }
        return hits;
    }
}
