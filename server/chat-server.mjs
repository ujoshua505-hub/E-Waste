
import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const app = express();

app.use(
    cors({
        origin: [
            "http://localhost:3000",
            "http://localhost:3001",
            "http://localhost:3002",
            "https://ecoloop-delta-two.vercel.app",
        ],
    })
);

app.use(express.json({ limit: "8mb" }));

const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
});

// If the first model is busy, the server tries the next model.
const MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
];

const SYSTEM_PROMPT =
    "You are Reco, the EcoLoop assistant. You help people with e-waste recycling, " +
    "safe handling of batteries and electronics, wiping personal data, and " +
    "booking pickups on EcoLoop. Keep answers short and simple. " +
    "If a question is not about these topics, politely say you can only help with e-waste. " +
    "Reply in the language the user writes in.";

app.get("/", (req, res) => {
    res.send("Chat server is running!");
});


// =========================================
// RECO CHAT ENDPOINT
// =========================================

app.post("/chat", async (req, res) => {
    try {
        const history = req.body.messages;

        if (!history || history.length === 0) {
            return res.status(400).json({
                error: "No messages sent."
            });
        }

        // Keep only the last 10 messages.
        const recent = history.slice(-10);

        const contents = [];

        for (let i = 0; i < recent.length; i++) {
            const msg = recent[i];

            // Skip bot messages at the very beginning.
            if (msg.role === "bot" && contents.length === 0) {
                continue;
            }

            let role = "user";

            if (msg.role === "bot") {
                role = "model";
            }

            contents.push({
                role: role,
                parts: [{ text: msg.text }]
            });
        }

        let reply = null;

        // Try each model until one works.
        for (let i = 0; i < MODELS.length; i++) {
            try {
                const response = await ai.models.generateContent({
                    model: MODELS[i],
                    contents: contents,
                    config: {
                        systemInstruction: SYSTEM_PROMPT
                    },
                });

                reply = response.text;
                break;

            } catch (err) {
                console.log(
                    "Model " + MODELS[i] + " failed. Status:",
                    err.status
                );
            }
        }

        if (reply === null) {
            return res.status(500).json({
                error: "All models are busy. Try again."
            });
        }

        res.json({ reply: reply });

    } catch (error) {
        console.error("Chat error:", error);

        res.status(500).json({
            error: "Chat service encountered an error."
        });
    }
});


// =========================================
// RECO - PHYSICAL CONDITION ANALYSIS
// =========================================

app.post("/reco/inspect", async (req, res) => {
    try {
        const { image, mimeType } = req.body;

        // Validate image input.
        if (!image || !mimeType) {
            return res.status(400).json({
                error: "Image and MIME type are required."
            });
        }

        const allowedTypes = [
            "image/jpeg",
            "image/png",
            "image/webp"
        ];

        if (!allowedTypes.includes(mimeType)) {
            return res.status(400).json({
                error: "Unsupported image format."
            });
        }

        // Validate encoded image size (maximum 5 MB decoded).
        const imageBuffer = Buffer.from(image, "base64");

        if (
            imageBuffer.length > 5 * 1024 * 1024 ||
            imageBuffer.length === 0 ||
            imageBuffer.toString("base64") !== image
        ) {
            return res.status(400).json({
                error: "Invalid image or image exceeds 5 MB."
            });
        }

        // RECO physical condition assessment prompt.
        const prompt = `
You are RECO, an AI-powered visual physical condition assessor for electronic devices in the EcoLoop e-waste management platform.

Your task is to inspect the provided device image and assess ONLY its visible external physical condition.

IMPORTANT: Be objective, conservative, and consistent. Do not exaggerate damage.

CLASSIFY THE DEVICE INTO EXACTLY ONE OF THESE FIVE CONDITIONS:

1. Excellent
- No visible physical damage.
- Device appears clean and well-maintained.
- No noticeable scratches, cracks, dents, or broken components.

2. Good
- Minor cosmetic wear.
- Small scratches, slight discoloration, or minor surface marks.
- Device structure and visible components remain intact.
- Minor cosmetic damage MUST NOT result in Poor.

3. Fair
- Noticeable cosmetic damage.
- Multiple scratches, moderate dents, worn surfaces, or small cracks.
- Device remains mostly structurally intact.
- Damage is more significant than ordinary cosmetic wear but does not indicate severe physical destruction.

4. Poor
- Significant visible physical damage.
- Major cracks, broken casing, damaged buttons, missing external components, or substantial structural damage.
- Damage must be clearly more serious than ordinary scratches or minor dents.

5. Critical
- Severe physical destruction.
- Extensive shattering, heavily fragmented casing, multiple missing components, or major structural disintegration.
- Use this classification only when the visible destruction is extreme.

CLASSIFICATION RULES:

- Never classify a device as Poor merely because it has scratches.
- Small scratches or minor cosmetic marks should generally be Good.
- Moderate cosmetic damage should generally be Fair.
- Poor requires clearly significant physical damage.
- Critical is reserved for extreme destruction.
- Assess the overall visible condition, not one isolated minor imperfection.
- Do not assume internal hardware damage, electrical faults, or functionality issues from appearance alone.
- Do not invent damage that cannot be seen in the image.
- If the image is unclear or important areas are not visible, acknowledge this limitation in the summary.
- Identify the device type based on visible evidence.
- Describe only observable physical characteristics.

OUTPUT REQUIREMENTS:

Return ONLY valid JSON in this exact structure:

{
  "deviceType": "Identified device name",
  "condition": "Excellent | Good | Fair | Poor | Critical",
  "summary": "A concise explanation of the overall visible physical condition.",
  "observations": [
    "First visible observation",
    "Second visible observation",
    "Third visible observation"
  ]
}

Additional output rules:
- The condition must be exactly one of the five defined levels.
- Provide 2 to 5 observations.
- Observations must describe actual visible details.
- Avoid exaggerated or dramatic language.
- Do not include repair recommendations, market value, pricing, or internal diagnostics.
- Do not include Markdown formatting or text outside the JSON.
`;

        // Send image and prompt to Gemini.
        const response = await ai.models.generateContent({
            model: "gemini-3.5-flash-lite",
            contents: [
                {
                    role: "user",
                    parts: [
                        { text: prompt },
                        {
                            inlineData: {
                                mimeType: mimeType,
                                data: image
                            }
                        }
                    ]
                }
            ],
            config: {
                responseMimeType: "application/json"
            }
        });

        // Read Gemini response.
        const rawResponse = response.text;

        if (!rawResponse) {
            throw new Error("Gemini returned an empty response.");
        }

        console.log("RECO raw response:", rawResponse);

        // Parse JSON response.
        let assessment;

        try {
            assessment = JSON.parse(rawResponse);
        } catch (parseError) {
            console.error("RECO JSON parsing failed:", parseError);
            throw new Error("Gemini returned invalid JSON.");
        }

        // Accepted condition levels.
        const validConditions = [
            "Excellent",
            "Good",
            "Fair",
            "Poor",
            "Critical"
        ];

        // Validate assessment structure.
        if (
            !assessment ||
            typeof assessment !== "object" ||
            !validConditions.includes(assessment.condition) ||
            typeof assessment.deviceType !== "string" ||
            !assessment.deviceType.trim() ||
            typeof assessment.summary !== "string" ||
            !assessment.summary.trim() ||
            !Array.isArray(assessment.observations) ||
            assessment.observations.length < 2 ||
            assessment.observations.length > 5 ||
            !assessment.observations.every(
                item => typeof item === "string" && item.trim().length > 0
            )
        ) {
            console.error("Invalid Gemini assessment:", assessment);
            throw new Error("Invalid assessment response.");
        }

        // Return successful assessment.
        res.json({
            success: true,
            assessment
        });

    } catch (error) {
        console.error("RECO inspection error:", error);

        res.status(500).json({
            error: "RECO could not analyze this image. Please try again."
        });
    }
});


// =========================================
// START SERVER
// =========================================

app.listen(8788, () => {
    console.log("Chat server running on http://localhost:8788");
});
