import React, { useState } from "react";

import './IndustryUpload.css';

import Parent from './Parent';

import { useAuthUser } from "./AuthProvider";

import robot from './images/robot.svg';
import drag from './images/drag-icon.svg';
import fetch from './images/fetch-icon.svg';

import DoneIcon from '@mui/icons-material/Done';
import KeyboardArrowDownIcon from '@mui/icons-material/KeyboardArrowDown';
import DeleteForeverOutlinedIcon from '@mui/icons-material/DeleteForeverOutlined';

import axios from 'axios';

import {
    Box,
    Typography,
    Button,
    TextField,
    Paper,
    List,
    ListItem,
    ListItemText,
    Stack,
    Divider,
    Select,
    MenuItem,
    LinearProgress
} from "@mui/material";

import { useNavigate } from "react-router-dom";

function IndustryUpload() {
    const user = useAuthUser();
    const navigate = useNavigate();

    const [file, setFile] = useState(null);
    const [uploadProgress, setUploadProgress] = useState(0);

    const [dataSource, setDataSource] = useState("");

    // For the "Data Source" select
    const handleDataSourceChange = (event) => {
        setDataSource(event.target.value);
    };

    const handleFileChange = (event) => {
        setFile(event.target.files[0]);
    };

    const handleFileUpload = async (event) => {
        if (!file) {
            alert("Please select a file first!");
            return;
          }

        const formData = new FormData();
        formData.append('file', file);

        setUploadProgress(5);

        await axios.post('http://localhost:8000/upload', formData, {
            onUploadProgress: (progressEvent) => {
                const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total);
                if (percentCompleted < 100) {
                    setUploadProgress(percentCompleted);
                }
            }
        })
        .then(response => {
            console.log(response);
            setUploadProgress(100);
        })
        .catch(error => {
            console.error("Upload failed:", error);
            alert("File upload failed.");
        });
    };

    const handleProceed = async () => {
        navigate("/chat");

        setFile(null);
        setDataSource("");
        setUploadProgress(0);
    }

    const handleDeleteFile = async () => {
        setFile(null);
        setDataSource("");
        setUploadProgress(0);
    }

    const body = (
        <main className="industryupload-content">
            <div className="robot-container">
                <div className="robot-img">
                    <img src={robot} alt="Demmand planner Bot" />
                </div>
                <b>Demmand planner Bot</b>
                <b>Hi <span>{user.name}</span>,</b>
            </div>
            <div className="upload-container">
                {uploadProgress == 0 && (
                    <div className="tile">
                        <div className="fetch-img">
                            <img src={fetch} />
                        </div>
                        <b className="title">Fetch Data</b>
                        <Box className="dropdown-box">
                            <Select
                                className="dropdown"
                                value={dataSource}
                                onChange={handleDataSourceChange}
                                // IconComponent={() => ( <img src={arrow} /> )}
                                IconComponent={KeyboardArrowDownIcon}
                                displayEmpty
                            >
                                <MenuItem value="" disabled>Select</MenuItem>
                                <MenuItem value="s3">S3</MenuItem>
                                <MenuItem value="azure">Azure</MenuItem>
                                <MenuItem value="aws">AWS</MenuItem>
                                <MenuItem value="gcp">GCP</MenuItem>
                            </Select>
                        </Box>
                        <button className="submit" type="submit"> Fetch Data </button>
                    </div>
                )}

                {uploadProgress == 0 && (
                    <Divider className="spacer"/>
                )}

                <div className="tile">
                    <div className="drag-img">
                        <img src={drag} />
                    </div>
                    <b className="title">Drag & drop your file or
                        <Button className="browse" variant="contained" component="label" disableElevation={true}>
                            Browse
                            <input type="file" hidden onChange={handleFileChange} accept=".csv,.xlsx" />
                        </Button>
                    </b>
                    <b className="content">Supported formates: Excel, csv/ Size: Up to 10MB</b>
                    {uploadProgress > 0 && (
                        <Box className="file-loader-main-box">
                            <Typography className="upload-file-title">Uploading file: File Name</Typography>

                            <Box>
                                <Box className="file-loader-box">
                                    <Typography className="upload-file-name">{file.name}</Typography>
                                    {uploadProgress == 100 && (
                                        <DoneIcon className="done-icon" />
                                    )}
                                    {uploadProgress == 100 && (
                                        <DeleteForeverOutlinedIcon className="delete-icon" onClick={handleDeleteFile} />
                                    )}
                                </Box>
                                <Box className="progress-box">
                                    <LinearProgress color="inherit" className="progress-bar" variant="determinate" value={uploadProgress} />
                                </Box>
                            </Box>
                        </Box>
                    )}
                    {uploadProgress != 100 && (
                        <Button className="submit" variant="contained" onClick={handleFileUpload} disabled={!file || uploadProgress > 0}>
                            Upload
                        </Button>
                    )}
                    {uploadProgress == 100 && (
                        <Button className="submit" variant="contained" onClick={handleProceed}>
                            Proceed
                        </Button>
                    )}
                </div>
            </div>
        </main>
    );

    return <Parent content={body} />;
}

export default IndustryUpload;
