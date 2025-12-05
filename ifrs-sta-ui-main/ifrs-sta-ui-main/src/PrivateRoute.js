import React from "react";
import { Navigate, Outlet } from "react-router-dom";
import { useAuthUser } from "./AuthProvider";

const PrivateRoute = () => {
    const user = useAuthUser();

    if (!user) return <Navigate to="/login" />;

    return <Outlet />;
};

export default PrivateRoute;
