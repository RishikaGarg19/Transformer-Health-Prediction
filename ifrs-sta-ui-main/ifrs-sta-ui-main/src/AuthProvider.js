import { useContext, createContext, useState } from "react";
import { useNavigate } from "react-router-dom";

const AuthContext = createContext();

const AuthProvider = ({ children }) => {
    const [user, setUser] = useState(null);
    const navigate = useNavigate();

    const loginAction = async (username, password) => {
        try {
            const formData = new FormData();

            formData.append("username", username);
            formData.append("password", password);

            const response = await fetch("http://localhost:8000/login", {
                method: "POST",
                body: formData,
                credentials: "include"
            });

            const data = await response.json();

            if (response.ok) {
                setUser(data.user);
                navigate("/home");
                return;
            } else {
                alert("Login failed");
            }
        } catch (err) {
            console.error(err);
        }
    };

    const reAuthAction = async (data) => {
        setUser(null);

        try {
            const response = await fetch("http://localhost:8000/user", { credentials: "include" });
            const data = await response.json();

            if (response.ok) {
                setUser(data.user);
            }
        } catch (err) {
            console.error(err);
        }
    };

    const logoutAction = async () => {
        await fetch("http://localhost:8000/logout", {
            method: "POST",
            credentials: "include",
        });

        setUser(null);
        navigate("/login");
    };

    return (
        <AuthContext.Provider value={{ user, loginAction, reAuthAction, logoutAction }}>
            {children}
        </AuthContext.Provider>
    );
};


export default AuthProvider;

export const useAuth = () => {
    return useContext(AuthContext);
};

export const useAuthUser = () => {
    return useAuth().user;
};