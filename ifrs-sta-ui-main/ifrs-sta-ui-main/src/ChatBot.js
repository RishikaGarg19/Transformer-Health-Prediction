import React, { useState } from "react";
import {
    Box,
    Typography,
    Button,
    TextField,
    Paper,
    List,
    ListItem,
    ListItemText,
    Divider,
    Select,
    MenuItem,
    LinearProgress
} from "@mui/material";
import ReactMarkdown from "react-markdown";

import robot from './images/robot.svg';

import './ChatBot.css';

import Parent from './Parent';

// If you want links in Markdown to open in new tabs:
const markdownComponents = {
    a: ({ node, ...props }) => (
        <a style={{ textAlign: 'start' }} {...props} target="_blank" rel="noopener noreferrer" />
    )
};

function ChatBot() {
    // Each "session" is an example in case you want multi-session chat
    const [sessions, setSessions] = useState([
        {
            id: 1,
            title: "Session 1",
            messages: [
                {
                    role: "assistant",
                    content: "Hello! Ask me about transformer data, events, and predictions!"
                }
            ],
            reports: [],
            graphs: []
        }
    ]);
    const [currentSessionId, setCurrentSessionId] = useState(1);

    // Some optional states for upload logic, data source, etc.
    const [uploadProgress, setUploadProgress] = useState(0);
    const [uploadedFileName, setUploadedFileName] = useState("");
    const [dataSource, setDataSource] = useState("");

    // The user's current text input
    const [input, setInput] = useState("");

    // Helper: find the current session from state
    const currentSession = sessions.find((s) => s.id === currentSessionId);

    // Start a new chat session
    const handleStartNewChat = () => {
        const newId = sessions.length + 1;
        const newSession = {
            id: newId,
            title: `Session ${newId}`,
            messages: [
                {
                    role: "assistant",
                    content: "Hello! Ask me about transformer data, events, and predictions!"
                }
            ],
            reports: [],
            graphs: []
        };
        setSessions([...sessions, newSession]);
        setCurrentSessionId(newId);
    };

    // Switch session
    const handleSelectSession = (sessionId) => {
        setCurrentSessionId(sessionId);
    };

    // Example only - not fully functional
    const handleFileUpload = (e) => {
        console.log("File upload is not implemented. Please adapt if needed.");
        // setUploadProgress(30) ...
        // setUploadedFileName("myfile.csv") ...
    };

    // For the "Data Source" select
    const handleDataSourceChange = (e) => {
        setDataSource(e.target.value);
    };

    // Send the user’s input to the backend
    const handleSend = async () => {
        if (!input.trim()) return;

        // 1) Add user message to conversation
        const userMsg = { role: "user", content: input };
        const updatedMessages = [...currentSession.messages, userMsg];

        // update session with user message
        setSessions((prev) =>
            prev.map((s) => (s.id === currentSessionId
                ? { ...s, messages: updatedMessages }
                : s
            ))
        );
        setInput("");

        // 2) Call the FastAPI backend
        try {
            // We will send the entire conversation to the backend,
            // so the backend can use OpenAI or custom logic as needed.
            const payload = { messages: updatedMessages };

            const resp = await fetch("http://localhost:8000/process_query", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            if (!resp.ok) {
                // If backend fails, show an error
                const errorReply = "Error from backend /process_query.";
                const newAssistantMsg = { role: "assistant", content: errorReply };
                const newConv = [...updatedMessages, newAssistantMsg];
                setSessions((prev) =>
                    prev.map((s) =>
                        s.id === currentSessionId ? { ...s, messages: newConv } : s
                    )
                );
            } else {
                // 3) Parse the JSON from the backend.  Suppose the backend
                //    returns { assistant_message, new_report?, new_graph? } 
                const data = await resp.json();
                // data.assistant_message (string)
                // data.new_report (optional)
                // data.new_graph (optional)

                // Add the assistant's response to the conversation
                const newAssistantMsg = {
                    role: "assistant",
                    content: data.assistant_message
                };
                const newConv = [...updatedMessages, newAssistantMsg];

                // If the backend provided a new report or new chart, incorporate them
                let updatedReports = [...currentSession.reports];
                let updatedGraphs = [...currentSession.graphs];
                if (data.new_report) {
                    updatedReports.push(data.new_report);
                }
                if (data.new_graph) {
                    updatedGraphs.push(data.new_graph);
                }

                // Save the updated session
                setSessions((prev) =>
                    prev.map((s) =>
                        s.id === currentSessionId
                            ? { ...s, messages: newConv, reports: updatedReports, graphs: updatedGraphs }
                            : s
                    )
                );
            }
        } catch (err) {
            console.error("Error calling /process_query:", err);
            const errorMsg = {
                role: "assistant",
                content: "Error calling /process_query endpoint."
            };
            const newMsgList = [...updatedMessages, errorMsg];
            setSessions((prev) =>
                prev.map((s) =>
                    s.id === currentSessionId ? { ...s, messages: newMsgList } : s
                )
            );
        }
    };

    // Support pressing Enter to send (without SHIFT)
    const handleKeyDown = (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    };

    // Render chat messages
    const renderMessages = () => {
        return currentSession.messages.map((msg, idx) => {
            const isUser = msg.role === "user";
            return (
                <Box
                    key={idx}
                    sx={{
                        textAlign: isUser ? "right" : "left",
                        mb: 1
                    }}
                >
                    <Paper
                        sx={{
                            display: "inline-block",
                            p: 1,
                            borderRadius: 2,
                            bgcolor: isUser ? "#e2ffc6" : "#f4f4f4"
                        }}
                    >
                        <ReactMarkdown className="message" components={markdownComponents}>
                            {msg.content}
                        </ReactMarkdown>
                    </Paper>
                </Box>
            );
        });
    };

    // Render the accumulated reports
    const renderReports = () => {
        if (!currentSession || currentSession.reports.length === 0) {
            return (
                <Typography variant="body2">
                    No reports yet. Ask something like “Give me a pie chart for predicted events in January 2025...”
                </Typography>
            );
        }
        return currentSession.reports.map((rep, idx) => (
            <Box key={idx} sx={{ mb: 4 }}>
                <Typography variant="h6">Report #{idx + 1}</Typography>
                <ReactMarkdown components={markdownComponents}>{rep}</ReactMarkdown>
            </Box>
        ));
    };

    // Render the charts
    const renderGraphs = () => {
        if (!currentSession || currentSession.graphs.length === 0) {
            return null;
        }
        return currentSession.graphs.map((g, idx) => (
            <Box key={idx} sx={{ mb: 2 }}>
                <Typography variant="subtitle1">{g.desc}</Typography>
                <img
                    src={`data:image/png;base64,${g.imageBase64}`}
                    alt={`chart-${idx}`}
                    style={{ maxWidth: "100%" }}
                />
            </Box>
        ));
    };

    const body = (
        <main className="chatbot-content">
            <Box
                sx={{
                    display: "flex",
                    flexDirection: "column",
                    maxHeight: "100%",
                    backgroundColor: "#F7F8FA"
                }}
            >
                {/* Main Content */}
                <Box className="contentBox"
                    sx={{
                        display: "flex",
                        flex: 1,
                        overflow: "hidden" // so scroll is in sub-boxes
                    }}
                >
                    {/* LEFT SIDEBAR */}
                    <Box
                        sx={{
                            width: "18%",
                            minWidth: 200,
                            backgroundColor: "#FAFAFA",
                            borderRight: "1px solid #ddd",
                            display: "flex",
                            flexDirection: "column",
                            gap: 3
                        }}
                    >
                        <Box sx={{ display: "flex", flexDirection: "row", alignItems: "center", gap: 2 }}>
                            <Box sx={{ display: "flex", alignSelf: "center", alignItems: "start" }}>
                            <img
                                className="robot-img"
                                src={robot}
                            />
                            </Box>
                            <Box sx={{ display: "flex", flexDirection: "column", alignItems: "start", gap: 0 }}>
                                <Typography variant="b" sx={{ fontWeight: 600 }}>
                                    Asset
                                </Typography>
                                <Typography variant="b" sx={{ fontWeight: 600 }}>
                                    Health Assistant
                                </Typography>
                            </Box>
                        </Box>

                        <Box sx={{ p: 2, borderBottom: "1px solid #ddd" }}>
                            <Typography variant="subtitle1" sx={{ fontWeight: 600 }}>
                                Recent Chats
                            </Typography>
                        </Box>

                        {/* List of sessions */}
                        <List sx={{ flex: 1, overflowY: "auto" }}>
                            {sessions.map((s) => (
                                <ListItem
                                    button
                                    key={s.id}
                                    onClick={() => handleSelectSession(s.id)}
                                    selected={s.id === currentSessionId}
                                >
                                    <ListItemText primary={s.title} />
                                </ListItem>
                            ))}
                        </List>

                        <Box sx={{ p: 2, borderTop: "1px solid #ddd" }}>
                            <Button variant="outlined" fullWidth onClick={handleStartNewChat}>
                                START NEW CHAT
                            </Button>
                        </Box>
                    </Box>

                    {/* CENTER: Chat Window */}
                    <Box
                        sx={{
                            flex: 1,
                            display: "flex",
                            flexDirection: "column",
                            backgroundColor: "#fff"
                        }}
                    >
                        {/* Optional "File Upload" bar at top */}
                        <Box
                            sx={{
                                display: "flex",
                                alignItems: "center",
                                p: 2,
                                borderBottom: "1px solid #ddd",
                                justifyContent: "space-between"
                            }}
                        >
                            <Typography variant="body1">
                                {uploadedFileName
                                    ? `File uploaded: ${uploadedFileName}`
                                    : "Click or drag a file here."}
                            </Typography>
                            <Box sx={{ display: "flex", alignItems: "center", gap: 2 }}>
                                <Select
                                    value={dataSource}
                                    onChange={handleDataSourceChange}
                                    displayEmpty
                                >
                                    <MenuItem value="" disabled>Fetch Data</MenuItem>
                                    <MenuItem value="s3">S3</MenuItem>
                                    <MenuItem value="azure">Azure</MenuItem>
                                    <MenuItem value="aws">AWS</MenuItem>
                                    <MenuItem value="gcp">GCP</MenuItem>
                                    <MenuItem value="upload">Upload</MenuItem>
                                </Select>

                                {dataSource === "upload" && (
                                    <Button variant="contained" component="label">
                                        Select File
                                        <input
                                            type="file"
                                            hidden
                                            onChange={handleFileUpload}
                                            accept=".csv,.xlsx,image/*"
                                        />
                                    </Button>
                                )}
                            </Box>
                        </Box>

                        {/* Upload progress (if used) */}
                        {uploadProgress > 0 && uploadProgress < 100 && (
                            <Box sx={{ px: 2 }}>
                                <Typography variant="body2">Uploading: {uploadedFileName}</Typography>
                                <LinearProgress variant="determinate" value={uploadProgress} />
                            </Box>
                        )}
                        {uploadProgress === 100 && uploadedFileName && (
                            <Box sx={{ px: 2 }}>
                                <Typography variant="body2">
                                    Upload complete: {uploadedFileName}
                                </Typography>
                            </Box>
                        )}

                        {/* Chat messages area */}
                        <Box
                            sx={{
                                flex: 1,
                                overflowY: "auto",
                                p: 2
                            }}
                        >
                            {renderMessages()}
                        </Box>

                        {/* Chat input area */}
                        <Box
                            sx={{
                                display: "flex",
                                p: 2,
                                borderTop: "1px solid #ddd"
                            }}
                        >
                            <TextField
                                fullWidth
                                variant="outlined"
                                placeholder='Ask: "Give me predicted event for TX-0003 on 2025-01-17?"'
                                value={input}
                                onChange={(e) => setInput(e.target.value)}
                                onKeyDown={handleKeyDown}
                                multiline
                            />
                            <Button
                                variant="contained"
                                sx={{ ml: 2, whiteSpace: "nowrap" }}
                                onClick={handleSend}
                            >
                                Send
                            </Button>
                        </Box>
                    </Box>

                    {/* RIGHT: Reports & Charts */}
                    <Box
                        sx={{
                            width: "28%",
                            minWidth: 250,
                            backgroundColor: "#F9FAFB",
                            borderLeft: "1px solid #ddd",
                            display: "flex",
                            flexDirection: "column",
                            p: 2,
                            overflowY: "auto"
                        }}
                    >
                        <Typography variant="h6" gutterBottom sx={{ fontWeight: 600 }}>
                            Overview
                        </Typography>
                        <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
                            (Here you can see any generated reports & charts)
                        </Typography>

                        <Divider sx={{ my: 1 }} />

                        <Typography variant="subtitle1" gutterBottom>
                            All Reports
                        </Typography>
                        {renderReports()}

                        <Divider sx={{ my: 2 }} />

                        <Typography variant="subtitle1" gutterBottom>
                            All Generated Charts
                        </Typography>
                        {renderGraphs()}
                    </Box>
                </Box>
            </Box>
        </main>
    );

    return <Parent content={body} />;
}

export default ChatBot;
