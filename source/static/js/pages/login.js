// 元素
const loginCard = document.querySelector(".card-wrapper");
const registerCard = document.getElementById("register-card");
const tabLogin = document.getElementById("tab-login");
const tabRegister = document.getElementById("tab-register");
const tabLogin2 = document.getElementById("tab-login2");
const tabRegister2 = document.getElementById("tab-register2");
const messageToast = document.getElementById("message-toast");

// 切换
function showLogin() {
  loginCard.classList.remove("hidden");
  registerCard.classList.add("hidden");
  tabLogin.classList.add("active");
  tabRegister.classList.remove("active");
  tabLogin2.classList.remove("active");
  tabRegister2.classList.add("active");
}
function showRegister() {
  registerCard.classList.remove("hidden");
  loginCard.classList.add("hidden");
  tabRegister.classList.add("active");
  tabLogin.classList.remove("active");
  tabRegister2.classList.remove("active");
  tabLogin2.classList.add("active");
}

tabLogin.addEventListener("click", showLogin);
tabLogin2.addEventListener("click", showLogin);
tabRegister.addEventListener("click", showRegister);
tabRegister2.addEventListener("click", showRegister);

// 消息提示
function showMessage(msg, type = "success") {
  const bg = {
    success: "bg-emerald-500",
    error: "bg-red-600",
    warning: "bg-yellow-500",
    info: "bg-blue-500"
  }[type];
  messageToast.className = `message-toast mb-6 p-3 rounded-lg text-center text-sm show ${bg}`;
  messageToast.textContent = msg;
  setTimeout(() => {
    messageToast.classList.remove("show");
    setTimeout(() => {
      messageToast.textContent = "";
    }, 300);
  }, 3600);
}

// 登录密码可见
const togglePwd = document.getElementById("toggle-pwd");
const loginPwd = document.getElementById("login-password");
togglePwd.addEventListener("click", () => {
  const v = loginPwd.type === "password" ? "text" : "password";
  loginPwd.type = v;
  const i = togglePwd.querySelector("i");
  i.classList.toggle("fa-eye-slash", v === "password");
  i.classList.toggle("fa-eye", v === "text");
});

// 记住用户名
document.addEventListener("DOMContentLoaded", () => {
  const u = localStorage.getItem("savedUser");
  if (u) {
    document.getElementById("login-username").value = u;
    document.getElementById("remember-me").checked = true;
  }
  const parallaxEls = Array.from(document.querySelectorAll(".parallax"));
  const onMove = (e) => {
    const cx = window.innerWidth / 2;
    const cy = window.innerHeight / 2;
    const dx = (e.clientX - cx) / cx;
    const dy = (e.clientY - cy) / cy;
    parallaxEls.forEach((el) => {
      const d = Number(el.dataset.depth || 10);
      const tx = -(dx * d);
      const ty = -(dy * d);
      el.style.transform = `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0)`;
    });
  };
  const resetParallax = () => {
    parallaxEls.forEach((el) => {
      el.style.transform = "translate3d(0,0,0)";
    });
  };
  window.addEventListener("mousemove", onMove, { passive: true });
  window.addEventListener("mouseleave", resetParallax, { passive: true });
});

// 登录提交
const loginForm = document.getElementById("login-form");
const loginBtn = document.getElementById("login-btn");
loginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const username = document.getElementById("login-username").value.trim();
  const password = document.getElementById("login-password").value.trim();
  const remember = document.getElementById("remember-me").checked;

  if (!username) {
    showMessage("请输入用户名", "error");
    loginForm.classList.add("shake");
    setTimeout(() => loginForm.classList.remove("shake"), 500);
    return;
  }
  if (!password) {
    showMessage("请输入密码", "error");
    loginForm.classList.add("shake");
    setTimeout(() => loginForm.classList.remove("shake"), 500);
    return;
  }

  loginBtn.disabled = true;
  loginBtn.innerHTML = '<i class="fas fa-spinner fa-spin mr-2"></i> 登录中...';

  try {
    const res = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password })
    });
    const data = await res.json();
    if (data.success) {
      showMessage("登录成功，正在跳转…", "success");
      if (remember) localStorage.setItem("savedUser", username);
      else localStorage.removeItem("savedUser");
      localStorage.setItem("token", data.token || "login");
      setTimeout(() => {
        window.location.href = "/dashboard";
      }, 1500);
    } else {
      throw new Error(data.message || "用户名或密码错误");
    }
  } catch (err) {
    showMessage(err.message, "error");
    loginForm.classList.add("shake");
    setTimeout(() => loginForm.classList.remove("shake"), 500);
  } finally {
    loginBtn.disabled = false;
    loginBtn.innerHTML = '<i class="fas fa-sign-in-alt mr-2"></i> 登录系统';
  }
});

// 注册提交
const regForm = document.getElementById("register-form");
const regBtn = document.getElementById("register-btn");
regForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const user = document.getElementById("reg-username").value.trim();
  const pwd = document.getElementById("reg-password").value.trim();
  const repwd = document.getElementById("reg-repassword").value.trim();
  const dept = document.getElementById("reg-department").value.trim();

  if (!user) return showMessage("请输入用户名", "error");
  if (!pwd || pwd.length < 6) return showMessage("密码至少6位", "error");
  if (pwd !== repwd) return showMessage("两次密码不一致", "error");
  if (!dept) return showMessage("请输入科室/身份", "error");

  regBtn.disabled = true;
  regBtn.innerHTML = '<i class="fas fa-spinner fa-spin mr-2"></i> 注册中…';

  try {
    const res = await fetch("/api/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: user, password: pwd, department: dept })
    });
    const data = await res.json();
    if (data.success) {
      showMessage("注册成功！请登录", "success");
      regForm.reset();
      setTimeout(showLogin, 1500);
    } else {
      throw new Error(data.message || "注册失败");
    }
  } catch (err) {
    showMessage(err.message, "error");
  } finally {
    regBtn.disabled = false;
    regBtn.innerHTML = '<i class="fas fa-user-plus mr-2"></i> 完成注册';
  }
});

// 回车登录/注册
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    if (!loginCard.classList.contains("hidden")) loginBtn.click();
    else regBtn.click();
  }
});
